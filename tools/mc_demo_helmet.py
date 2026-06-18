"""BoT-SORT tracking demo for the helmet YOLO11/YOLO26 ONNX model.

The model is an Ultralytics end-to-end export (NMS embedded), input
images[1,3,640,640], output output0[1,300,6] = [x1,y1,x2,y2,conf,cls]
in letterboxed 640x640 coordinates. Classes: {0: helmet, 1: head}.
"""
import argparse
import time
import glob
import ctypes
import os.path as osp
from collections import deque
from pathlib import Path
import sys

sys.path.append('.')


def _preload_cuda_libs():
    """Preload CUDA/cuDNN .so from nvidia-*-cu11 pip packages so that
    onnxruntime-gpu's CUDAExecutionProvider can dlopen them without the
    caller having to export LD_LIBRARY_PATH. No-op if not found (CPU run)."""
    import nvidia
    base = osp.dirname(nvidia.__file__)
    # order matters: cublas/cudnn depend on cudart
    for sub in ('cuda_runtime', 'cublas', 'cudnn', 'cufft', 'curand', 'cuda_nvrtc'):
        for so in sorted(glob.glob(osp.join(base, sub, 'lib', '*.so*'))):
            if 'nvblas' in osp.basename(so):
                continue  # nvblas emits noisy config warnings and is not needed
            try:
                ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


try:
    _preload_cuda_libs()
except Exception:
    pass

import cv2
import numpy as np
import onnxruntime as ort

from yolov7.utils.datasets import LoadImages, letterbox
from yolov7.utils.general import increment_path
from yolov7.utils.plots import plot_one_box

from tracker.mc_bot_sort import BoTSORT
from tracker.tracking_utils.timer import Timer

CLASS_NAMES = {0: 'helmet', 1: 'head'}
trackerTimer = Timer()
timer = Timer()


def preprocess(im0, imgsz, stride=32):
    """Letterbox to imgsz, BGR->RGB, HWC->CHW, normalize."""
    img = letterbox(im0, imgsz, stride=stride, auto=False)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, to CHW
    img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
    return img[None]  # add batch dim


def run_onnx(session, input_name, img):
    return session.run(None, {input_name: img})[0]  # (1, 300, 6)


def scale_coords_np(img1_shape, coords, img0_shape):
    """numpy version of yolov7 scale_coords (letterbox -> original image)."""
    gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
    pad_w = (img1_shape[1] - img0_shape[1] * gain) / 2
    pad_h = (img1_shape[0] - img0_shape[0] * gain) / 2
    coords[:, [0, 2]] -= pad_w
    coords[:, [1, 3]] -= pad_h
    coords[:, :4] /= gain
    coords[:, [0, 2]] = coords[:, [0, 2]].clip(0, img0_shape[1])
    coords[:, [1, 3]] = coords[:, [1, 3]].clip(0, img0_shape[0])
    return coords


def draw_stats(im0, frame_idx, total_frames, fps, num_tracks):
    """Overlay total frames, processing FPS and current track count top-left."""
    total_txt = str(total_frames) if total_frames > 0 else '?'
    lines = [
        f'Frame: {frame_idx}/{total_txt}',
        f'FPS: {fps:.1f}',
        f'Tracks: {num_tracks}',
    ]
    x, y0, dy = 10, 28, 30
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
    # semi-transparent background box for readability
    w = max(cv2.getTextSize(t, font, scale, thick)[0][0] for t in lines) + 20
    h = y0 + dy * (len(lines) - 1) + 12
    overlay = im0.copy()
    cv2.rectangle(overlay, (5, 5), (5 + w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, im0, 0.55, 0, im0)
    for i, t in enumerate(lines):
        cv2.putText(im0, t, (x, y0 + i * dy), font, scale, (0, 255, 255), thick, cv2.LINE_AA)


def detect(opt):
    source = opt.source
    imgsz = opt.img_size
    save_img = not opt.nosave and not source.endswith('.txt')

    save_dir = Path(increment_path(Path(opt.project) / opt.name, exist_ok=opt.exist_ok))
    save_dir.mkdir(parents=True, exist_ok=True)

    # Load ONNX model
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if opt.device != 'cpu' \
        else ['CPUExecutionProvider']
    session = ort.InferenceSession(opt.weights, providers=providers)
    input_name = session.get_inputs()[0].name
    active = session.get_providers()
    print('ONNX providers in use:', active)
    if opt.device != 'cpu' and 'CUDAExecutionProvider' not in active:
        print('WARNING: requested GPU but CUDAExecutionProvider unavailable; running on CPU.')

    names = CLASS_NAMES
    colors = {0: (0, 200, 0), 1: (0, 0, 255)}  # helmet=green, head=red

    dataset = LoadImages(source, img_size=imgsz, stride=32)
    tracker = BoTSORT(opt, frame_rate=opt.fps)

    # total frame count for the overlay (videos only)
    total_frames = 0
    cap = cv2.VideoCapture(source) if not source.endswith('.txt') else None
    if cap is not None and cap.isOpened():
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

    vid_path, vid_writer = None, None
    results = []
    fn = 0
    fps_window = deque(maxlen=30)  # recent per-frame times for sliding-window FPS
    t0 = time.time()

    for path, _, im0s, vid_cap in dataset:
        fn += 1
        timer.tic()
        im0 = im0s
        img = preprocess(im0, imgsz)

        pred = run_onnx(session, input_name, img)[0]  # (300, 6)

        # filter padded/zero rows by confidence
        pred = pred[pred[:, 4] > opt.conf_thres]

        detections = np.empty((0, 6), dtype=np.float32)
        if len(pred):
            boxes = scale_coords_np((imgsz, imgsz), pred[:, :4].copy(), im0.shape).round()
            detections = pred.copy()
            detections[:, :4] = boxes

        trackerTimer.tic()
        online_targets = tracker.update(detections, im0)
        trackerTimer.toc()
        timer.toc()

        num_tracks = 0
        for t in online_targets:
            tlwh = t.tlwh
            tid = t.track_id
            tcls = int(t.cls)
            if tlwh[2] * tlwh[3] > opt.min_box_area:
                num_tracks += 1
                results.append(
                    f"{fn},{tid},{tlwh[0]:.2f},{tlwh[1]:.2f},{tlwh[2]:.2f},{tlwh[3]:.2f},{t.score:.2f},{tcls},-1,-1\n"
                )
                if save_img or opt.view_img:
                    label = f'{tid} {names.get(tcls, tcls)}'
                    plot_one_box(t.tlbr, im0, label=label,
                                 color=colors.get(tcls, (255, 0, 0)), line_thickness=2)

        if save_img or opt.view_img:
            fps_window.append(timer.diff)
            cur_fps = len(fps_window) / max(sum(fps_window), 1e-6)
            draw_stats(im0, fn, total_frames, cur_fps, num_tracks)

        if opt.view_img:
            cv2.imshow('BoT-SORT', im0)
            cv2.waitKey(1)

        if save_img:
            save_path = str(save_dir / Path(path).name)
            if dataset.mode == 'image':
                cv2.imwrite(save_path, im0)
            else:
                if vid_path != save_path:
                    vid_path = save_path
                    if isinstance(vid_writer, cv2.VideoWriter):
                        vid_writer.release()
                    if vid_cap:
                        fps = vid_cap.get(cv2.CAP_PROP_FPS)
                        w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    else:
                        fps, w, h = opt.fps, im0.shape[1], im0.shape[0]
                    save_path = str(Path(save_path).with_suffix('.mp4'))
                    vid_writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'),
                                                 fps, (w, h))
                vid_writer.write(im0)

    if isinstance(vid_writer, cv2.VideoWriter):
        vid_writer.release()

    res_file = str(save_dir / (opt.name + '.txt'))
    with open(res_file, 'w') as f:
        f.writelines(results)
    print(f'save results to {res_file}')
    print(f'Done. ({time.time() - t0:.3f}s)')


def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str,
                        default='helmet_models/comp-2-freeze10_op18.onnx',
                        help='ONNX model path (opset<=18 for onnxruntime on py3.7)')
    parser.add_argument('--source', type=str, default='inference/images',
                        help='file/dir/video, e.g. video.mp4 or img folder')
    parser.add_argument('--img-size', type=int, default=640, help='inference size (model is 640)')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='object confidence threshold')
    parser.add_argument('--device', default='0', help="cuda device '0' or 'cpu'")
    parser.add_argument('--view-img', action='store_true', help='display results')
    parser.add_argument('--nosave', action='store_true', help='do not save images/videos')
    parser.add_argument('--project', default='runs/track', help='save results to project/name')
    parser.add_argument('--name', default='helmet', help='save results to project/name')
    parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok')
    parser.add_argument('--fps', type=float, default=30.0, help='video fps for track buffer')

    # tracking args
    parser.add_argument('--track_high_thresh', type=float, default=0.5, help='high det threshold')
    parser.add_argument('--track_low_thresh', default=0.1, type=float, help='low det threshold')
    parser.add_argument('--new_track_thresh', default=0.6, type=float, help='new track thresh')
    parser.add_argument('--track_buffer', type=int, default=30, help='frames to keep lost tracks')
    parser.add_argument('--match_thresh', type=float, default=0.8, help='matching threshold')
    parser.add_argument('--aspect_ratio_thresh', type=float, default=1.6, help='aspect ratio filter')
    parser.add_argument('--min_box_area', type=float, default=10, help='filter out tiny boxes')
    parser.add_argument('--fuse-score', dest='mot20', default=False, action='store_true',
                        help='fuse score and iou for association')

    # CMC
    parser.add_argument('--cmc-method', default='sparseOptFlow', type=str,
                        help='cmc method: sparseOptFlow | file | orb | ecc')

    # ReID (off by default for helmet/head)
    parser.add_argument('--with-reid', dest='with_reid', default=False, action='store_true',
                        help='with ReID module')
    parser.add_argument('--fast-reid-config', dest='fast_reid_config',
                        default=r'fast_reid/configs/MOT17/sbs_S50.yml', type=str, help='reid config')
    parser.add_argument('--fast-reid-weights', dest='fast_reid_weights',
                        default=r'pretrained/mot17_sbs_S50.pth', type=str, help='reid weights')
    parser.add_argument('--proximity_thresh', type=float, default=0.5, help='reid proximity thresh')
    parser.add_argument('--appearance_thresh', type=float, default=0.25, help='reid appearance thresh')
    return parser


if __name__ == '__main__':
    opt = make_parser().parse_args()
    opt.jde = False
    opt.ablation = False
    print(opt)
    detect(opt)

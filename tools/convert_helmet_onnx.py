"""Relabel the helmet YOLO ONNX to opset<=18 / IR<=8 so it loads under
onnxruntime 1.14.1 on Python 3.7 (botsort_env).

The exported model uses IR 9 / opset 19 (PyTorch 2.5.1), but its ops all
exist in opset 18, so only the version *labels* need lowering -- no real
operator conversion. Run once after dropping a new .onnx export in.

    python tools/convert_helmet_onnx.py \
        --src helmet_models/comp-2-freeze10.onnx \
        --dst helmet_models/comp-2-freeze10_op18.onnx
"""
import argparse
import onnx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='source onnx (opset 19 / IR 9)')
    ap.add_argument('--dst', required=True, help='output onnx (opset 18 / IR 8)')
    ap.add_argument('--ir', type=int, default=8, help='target IR version')
    ap.add_argument('--opset', type=int, default=18, help='target ai.onnx opset')
    args = ap.parse_args()

    m = onnx.load(args.src)
    print(f'src: IR={m.ir_version}, opsets={[(o.domain or "ai.onnx", o.version) for o in m.opset_import]}')
    if m.ir_version > args.ir:
        m.ir_version = args.ir
    for op in m.opset_import:
        if op.domain in ('', 'ai.onnx') and op.version > args.opset:
            op.version = args.opset
    onnx.save(m, args.dst)
    print(f'saved {args.dst}: IR={m.ir_version}, '
          f'opsets={[(o.domain or "ai.onnx", o.version) for o in m.opset_import]}')


if __name__ == '__main__':
    main()

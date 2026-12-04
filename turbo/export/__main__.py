"""python -m turbo.export {cb0,adapter,voice,voices,flow-tm,manifest} ...   (see each module's docstring)

The exports run on the CPU (CUDA is hidden, nothing needs a GPU) except `voices`, which encodes the reference audio
with the GPU encoders.
"""
import os
import sys

USAGE = __doc__ + "\ncb0: export_cb0.py, adapter: export_adapter.py, voice / voices: make_voice.py / encode_voices.py"


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("cb0", "adapter", "voice", "voices", "flow-tm", "manifest"):
        raise SystemExit(USAGE)
    cmd, argv = sys.argv[1], sys.argv[2:]
    if cmd != "voices":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if cmd == "cb0":
        from . import export_cb0 as m
    elif cmd == "adapter":
        from . import export_adapter as m
    elif cmd == "flow-tm":
        from . import export_flow_tm as m
    elif cmd == "manifest":
        from . import manifest as m
    elif cmd == "voice":
        from . import make_voice as m
    else:
        from . import encode_voices as m
    m.main(argv)


if __name__ == "__main__":
    main()

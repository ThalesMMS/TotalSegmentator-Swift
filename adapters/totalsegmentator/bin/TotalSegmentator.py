import argparse
from .._native import call

def validate_device_type(value):
    try:
        return call("validate_device", value=value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc

def main():
    raise SystemExit("Full TotalSegmentator CLI has not been ported. Use ts-swift --help for the implemented native operations.")

if __name__ == "__main__":
    main()

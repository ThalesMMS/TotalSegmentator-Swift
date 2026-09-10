import argparse
import os
import sys
from .._native import call, executable


def validate_device_type(value):
    try:
        return call('validate_device',value=value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main():
    # Python only resolves the native executable; all CLI parsing and inference run in Swift.
    binary=str(executable())
    os.execv(binary,[binary,'segment',*sys.argv[1:]])


if __name__=='__main__': main()

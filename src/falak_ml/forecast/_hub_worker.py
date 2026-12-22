# SPDX-License-Identifier: SUL-1.0
"""One process of _hub_devices, which holds a pretrained model."""

from falak_ml.forecast import _device_line


def main() -> None:
    """Answers one request after another until the parent leaves."""
    line = _device_line.Line()
    model = line.receive()
    while True:
        history, future, freq = line.receive()
        try:
            result = model(history, future, freq=freq)
        except Exception as error:  # pylint: disable=broad-exception-caught
            line.fail(error)
        else:
            line.send("done", result)


if __name__ == "__main__":
    main()

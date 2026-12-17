from pytest import CaptureFixture

from agentfoundry import main


def test_main(capsys: CaptureFixture[str]) -> None:
    main()

    captured = capsys.readouterr()

    assert captured.out == "Hello from agentfoundry!\n"
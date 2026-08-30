##Responsibility:Text → WAV using Piper.
import subprocess
import sys


class PiperTTS:
    def __init__(
        self,
        model_path: str = r"voices\en_US-lessac-medium.onnx",
        output_file: str = "response.wav",
    ):
        self.model_path = model_path
        self.output_file = output_file

    def synthesize(self, text: str) -> str:
        print("Generating speech...")

        subprocess.run(
            [
                sys.executable,
                "-m",
                "piper",
                "-m",
                self.model_path,
                "-f",
                self.output_file,
                "--",
                text,
            ],
            check=True,
        )

        print("Speech generated.")

        return self.output_file
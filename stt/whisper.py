##Responsibility:Convert audio → text.
from faster_whisper import WhisperModel


class WhisperSTT:
    def __init__(
        self,
        model_name: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
    ):
        print("Loading Whisper...")

        self.model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
        )

    def transcribe(self, audio_file: str) -> str:
        print("Transcribing...")

        segments, _ = self.model.transcribe(audio_file)

        text = "".join(segment.text for segment in segments).strip()

        return text
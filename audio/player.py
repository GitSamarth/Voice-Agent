##Responsibility:Play generated WAV files.
import winsound


class AudioPlayer:
    def play(self, audio_file: str) -> None:
        winsound.PlaySound(
            audio_file,
            winsound.SND_FILENAME,
        )
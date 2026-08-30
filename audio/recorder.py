##Responsibility:

##Only microphone recording.
import sounddevice as sd
from scipy.io.wavfile import write


class AudioRecorder:
    def __init__(
        self,
        sample_rate: int = 16000,
        duration: int = 5,
        output_file: str = "audio.wav",
    ):
        self.sample_rate = sample_rate
        self.duration = duration
        self.output_file = output_file

    def record(self) -> str:
        print("\nSpeak now...")

        audio = sd.rec(
            int(self.duration * self.sample_rate),
            samplerate=self.sample_rate,
            channels=1,
        )

        sd.wait()

        write(self.output_file, self.sample_rate, audio)

        print("Recording complete.")

        return self.output_file
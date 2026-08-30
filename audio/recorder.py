from collections import deque

import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write

from vad.detector import VADDetector


class AudioRecorder:
    def __init__(
        self,
        detector: VADDetector,
        sample_rate: int = 16000,
        frame_duration_ms: int = 32,
        silence_duration: float = 0.8,
        pre_roll_duration: float = 0.2,
        min_speech_duration: float = 0.1,
        max_recording_duration: float = 15.0,
        output_file: str = "audio.wav",
    ):
        self.detector = detector
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.output_file = output_file

        self.frame_size = int(
            sample_rate * frame_duration_ms / 1000
        )

        self.silence_frames_required = int(
            silence_duration
            / (frame_duration_ms / 1000)
        )

        self.pre_roll_frames = int(
            pre_roll_duration
            / (frame_duration_ms / 1000)
        )

        self.min_speech_frames = max(
            1,
            int(
                min_speech_duration
                / (frame_duration_ms / 1000)
            ),
        )

        self.max_recording_frames = int(
            max_recording_duration
            / (frame_duration_ms / 1000)
        )

    def record(self) -> str|None:
        print("\nListening...")
        print("Speak now...")

        pre_roll = deque(
            maxlen=self.pre_roll_frames
        )

        recorded_frames = []

        speech_started = False
        speech_frame_count = 0
        silence_frame_count = 0

        total_frames = 0

        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=self.frame_size,
        ) as stream:

            while total_frames < self.max_recording_frames:
                audio, overflowed = stream.read(
                    self.frame_size
                )

                if overflowed:
                    print("Warning: audio buffer overflow.")

                audio = np.asarray(audio)

                audio_bytes = audio.tobytes()

                speech = self.detector.is_speech(
                    audio_bytes
                )

                total_frames += 1

                if not speech_started:
                    pre_roll.append(audio.copy())

                    if speech:
                        speech_frame_count += 1
                    else:
                        speech_frame_count = 0

                    if (
                        speech_frame_count
                        >= self.min_speech_frames
                    ):
                        speech_started = True

                        recorded_frames.extend(
                            list(pre_roll)
                        )

                        pre_roll.clear()

                        print("Speech detected.")

                    continue

                recorded_frames.append(audio.copy())

                if speech:
                    silence_frame_count = 0
                else:
                    silence_frame_count += 1

                if (
                    silence_frame_count
                    >= self.silence_frames_required
                ):
                    print("End of speech detected.")
                    break

        if not recorded_frames:
            print("No speech detected. Ending conversation.")
            return None

        audio_data = np.concatenate(
            recorded_frames,
            axis=0,
        )

        write(
            self.output_file,
            self.sample_rate,
            audio_data,
        )

        print("Recording complete.")

        return self.output_file
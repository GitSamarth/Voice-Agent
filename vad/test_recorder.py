from audio.recorder import AudioRecorder
from pysilero_vad import SileroVoiceActivityDetector
from vad.detector import VADDetector


def main():
    silero = SileroVoiceActivityDetector()

    detector = VADDetector(
        vad=silero,
        speech_threshold=0.5,
    )

    recorder = AudioRecorder(
        detector=detector,
        sample_rate=16000,
        frame_duration_ms=32,
        silence_duration=2.5,
        pre_roll_duration=0.2,
        min_speech_duration=0.1,
        max_recording_duration=15.0,
        output_file="audio.wav",
    )

    recorder.record()


if __name__ == "__main__":
    main()
import sounddevice as sd

from pysilero_vad import SileroVoiceActivityDetector

from vad.detector import VADDetector


SAMPLE_RATE = 16000
FRAME_DURATION_MS = 32
FRAME_SIZE = int(
    SAMPLE_RATE * FRAME_DURATION_MS / 1000
)


silero = SileroVoiceActivityDetector()

detector = VADDetector(
    vad=silero,
    speech_threshold=0.5,
)


def main():
    print("VAD detector test started.")
    print("Speak into your microphone...")
    print("Press Ctrl+C to stop.\n")

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME_SIZE,
        ) as stream:

            while True:
                audio, _ = stream.read(FRAME_SIZE)

                audio_bytes = audio.tobytes()

                speech = detector.is_speech(audio_bytes)

                if speech:
                    print("SPEECH")
                else:
                    print("SILENCE")

    except KeyboardInterrupt:
        print("\nVAD detector test stopped.")


if __name__ == "__main__":
    main()
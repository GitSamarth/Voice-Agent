class VADDetector:
    def __init__(
        self,
        vad,
        speech_threshold: float = 0.5,
        silence_duration: float = 0.8,
        frame_duration: float = 0.032,
    ):
        self.vad = vad
        self.speech_threshold = speech_threshold
        self.silence_duration = silence_duration
        self.frame_duration = frame_duration

        self.silence_frames_required = int(
            silence_duration / frame_duration
        )

    def is_speech(self, audio_bytes: bytes) -> bool:
        probability = self.vad(audio_bytes)

        return probability >= self.speech_threshold

    def required_silence_frames(self) -> int:
        return self.silence_frames_required
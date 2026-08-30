##Responsibility:Initialize and run the voice AI agent.
from audio.recorder import AudioRecorder
from audio.player import AudioPlayer
from stt.whisper import WhisperSTT
from llm.groq_client import GroqLLM
from tts.piper import PiperTTS
from agent.agent import VoiceAgent


def main() -> None:
    recorder = AudioRecorder(
        sample_rate=16000,
        duration=5,
        output_file="audio.wav",
    )

    stt = WhisperSTT(
        model_name="base",
        device="cpu",
        compute_type="int8",
    )

    llm = GroqLLM(
        model="openai/gpt-oss-20b",
    )

    tts = PiperTTS(
        model_path=r"voices\en_US-lessac-medium.onnx",
        output_file="response.wav",
    )

    player = AudioPlayer()

    agent = VoiceAgent(
        recorder=recorder,
        stt=stt,
        llm=llm,
        tts=tts,
        player=player,
    )

    agent.run_once()


if __name__ == "__main__":
    main()
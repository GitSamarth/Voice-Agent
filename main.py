from audio.recorder import AudioRecorder
from audio.player import AudioPlayer

from stt.whisper import WhisperSTT
from llm.groq_client import GroqLLM
from tts.piper import PiperTTS

from agent.agent import VoiceAgent
from agent.memory import ConversationMemory
from agent.tools import (
    CalculatorTool,
    CurrentTimeTool,
    WeatherTool,
    WebSearchTool,
)

from pysilero_vad import SileroVoiceActivityDetector
from vad.detector import VADDetector


def main() -> None:

    # -------------------------
    # Voice Activity Detection
    # -------------------------

    silero = SileroVoiceActivityDetector()

    vad_detector = VADDetector(
        vad=silero,
        speech_threshold=0.5,
    )

    # -------------------------
    # Audio Recorder
    # -------------------------

    recorder = AudioRecorder(
        detector=vad_detector,
        sample_rate=16000,
        frame_duration_ms=32,
        silence_duration=2.5,
        pre_roll_duration=0.2,
        min_speech_duration=0.1,
        max_recording_duration=15.0,
        output_file="audio.wav",
    )

    # -------------------------
    # Speech-to-Text
    # -------------------------

    stt = WhisperSTT(
        model_name="base",
        device="cpu",
        compute_type="int8",
    )

    # -------------------------
    # LLM
    # -------------------------

    llm = GroqLLM(
        model="openai/gpt-oss-20b",
    )

    # -------------------------
    # Text-to-Speech
    # -------------------------

    tts = PiperTTS(
        model_path=r"voices\en_US-lessac-medium.onnx",
        output_file="response.wav",
    )

    # -------------------------
    # Audio Playback
    # -------------------------

    player = AudioPlayer()

    # -------------------------
    # Conversation Memory
    # -------------------------

    memory = ConversationMemory(
        max_messages=10
    )

    # -------------------------
    # Tools
    # -------------------------

    calculator = CalculatorTool()
    current_time = CurrentTimeTool()
    weather = WeatherTool()
    web_search = WebSearchTool()

    tools = {
        "calculator": calculator,
        "get_current_time": current_time,
        "get_weather": weather,
        "web_search": web_search,
    }

    # -------------------------
    # Voice Agent
    # -------------------------

    agent = VoiceAgent(
        recorder=recorder,
        stt=stt,
        llm=llm,
        tts=tts,
        player=player,
        memory=memory,
        tools=tools,
    )

    # -------------------------
    # Conversation loop
    # -------------------------

    while True:

        if not agent.run_once():
            print("Conversation ended.")
            break


if __name__ == "__main__":
    main()
##This is the most important architectural file.

##Responsibility:Orchestrate the pipeline and manage the flow of data between components.
class VoiceAgent:
    def __init__(
        self,
        recorder,
        stt,
        llm,
        tts,
        player,
    ):
        self.recorder = recorder
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.player = player

    def run_once(self) -> None:
        # 1. Record
        audio_file = self.recorder.record()

        # 2. Speech -> Text
        text = self.stt.transcribe(audio_file)

        print("You:", text)

        if not text:
            print("No speech detected.")
            return

        # 3. Text -> LLM response
        print("Thinking...")

        answer = self.llm.generate(text)

        print("AI:", answer)

        # 4. Text -> Speech
        output_file = self.tts.synthesize(answer)

        # 5. Play response
        print("Playing response...")

        self.player.play(output_file)

        print("Done.")
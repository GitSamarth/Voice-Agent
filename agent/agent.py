##This is the most important architectural file.
##Responsibility:
##Orchestrate the pipeline and manage the flow of data between components.

class VoiceAgent:
    def __init__(
        self,
        recorder,
        stt,
        llm,
        tts,
        player,
        memory,
    ):
        self.recorder = recorder
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.player = player
        self.memory = memory

    def run_once(self) -> bool:

        # 1. Record
        audio_file = self.recorder.record()

        if audio_file is None:
            return False

        # 2. Speech -> Text
        text = self.stt.transcribe(audio_file)

        print("You:", text)

        if not text:
            print("No speech detected.")
            return False

        # 3. Add user message to memory
        self.memory.add_user_message(text)

        # 4. Text + conversation history -> LLM
        print("Thinking...")

        messages = self.memory.get_messages()

        answer = self.llm.generate(messages)

        # 5. Store assistant response
        self.memory.add_assistant_message(answer)

        print("AI:", answer)

        # 6. Text -> Speech
        output_file = self.tts.synthesize(answer)

        # 7. Play response
        print("Playing response...")

        self.player.play(output_file)

        print("Done.")
        
        return True
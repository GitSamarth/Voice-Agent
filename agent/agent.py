## This is the main orchestration layer.
##
## Responsibility:
## Coordinate recording, STT, memory, LLM,
## tool execution, TTS, and playback.
##
## Phase 5:
## Measure latency of each major pipeline stage.

import json
import time


class VoiceAgent:
    def __init__(
        self,
        recorder,
        stt,
        llm,
        tts,
        player,
        memory,
        tools,
    ):
        self.recorder = recorder
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.player = player
        self.memory = memory
        self.tools = tools

    def run_once(self) -> bool:

        # -------------------------
        # Total latency timer
        # -------------------------

        total_start = time.perf_counter()

        # -------------------------
        # 1. Record
        # -------------------------

        record_start = time.perf_counter()

        audio_file = self.recorder.record()

        record_time = (
            time.perf_counter() - record_start
        )

        if audio_file is None:
            return False

        # -------------------------
        # 2. Speech -> Text
        # -------------------------

        print("Transcribing...")

        stt_start = time.perf_counter()

        text = self.stt.transcribe(audio_file)

        stt_time = (
            time.perf_counter() - stt_start
        )

        print("You:", text)

        if not text:
            print("No speech detected.")
            return False

        # -------------------------
        # 3. Add user message
        # -------------------------

        self.memory.add_user_message(text)

        # -------------------------
        # 4. First LLM call
        # -------------------------

        print("Thinking...")

        llm_start = time.perf_counter()

        conversation_messages = (
            self.memory.get_messages()
        )

        tool_schemas = [
            tool.schema()
            for tool in self.tools.values()
        ]

        response_message = self.llm.generate(
            conversation_messages,
            tools=tool_schemas,
            tool_choice="auto",
        )

        llm_time = (
            time.perf_counter() - llm_start
        )

        # -------------------------
        # 5. Handle tool calls
        # -------------------------

        tool_time = 0.0
        final_llm_time = 0.0

        if response_message.tool_calls:

            tool_outputs = []

            for tool_call in (
                response_message.tool_calls
            ):

                tool_name = (
                    tool_call.function.name
                )

                if tool_name not in self.tools:
                    raise RuntimeError(
                        f"Unknown tool requested: "
                        f"{tool_name}"
                    )

                try:
                    arguments = json.loads(
                        tool_call.function.arguments
                    )
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Invalid arguments for tool "
                        f"'{tool_name}'."
                    ) from exc

                # -------------------------
                # Execute tool
                # -------------------------

                tool_start = time.perf_counter()

                tool = self.tools[tool_name]

                try:
                    result = tool.run(
                        **arguments
                    )
                except Exception as exc:
                    result = (
                        f"Tool '{tool_name}' failed: "
                        f"{exc}"
                    )

                tool_time += (
                    time.perf_counter()
                    - tool_start
                )

                print(
                    f"Tool used: {tool_name}"
                )

                tool_outputs.append(
                    {
                        "tool": tool_name,
                        "result": str(result),
                    }
                )

            # -------------------------
            # Build final-answer prompt
            # -------------------------

            tool_result_text = "\n\n".join(
                (
                    f"Tool: {item['tool']}\n"
                    f"Result:\n{item['result']}"
                )
                for item in tool_outputs
            )

            final_messages = [
                {
                    "role": "user",
                    "content": (
                        "Answer the user's latest "
                        "question using the tool result "
                        "below.\n\n"
                        f"User question:\n{text}\n\n"
                        f"Tool result:\n"
                        f"{tool_result_text}\n\n"
                        "Do not call any tools. "
                        "Give only the concise final "
                        "answer that should be spoken "
                        "to the user."
                    ),
                }
            ]

            # -------------------------
            # Final LLM call
            # -------------------------

            final_llm_start = time.perf_counter()

            response_message = self.llm.generate(
                final_messages
            )

            final_llm_time = (
                time.perf_counter()
                - final_llm_start
            )

        # -------------------------
        # 6. Final LLM response
        # -------------------------

        answer = response_message.content

        if not answer:
            raise RuntimeError(
                "LLM returned an empty response."
            )

        answer = answer.strip()

        self.memory.add_assistant_message(
            answer
        )

        print("AI:", answer)

        # -------------------------
        # 7. Text -> Speech
        # -------------------------

        tts_start = time.perf_counter()

        output_file = self.tts.synthesize(
            answer
        )

        tts_time = (
            time.perf_counter() - tts_start
        )

        # -------------------------
        # 8. Play response
        # -------------------------

        print("Playing response...")

        playback_start = time.perf_counter()

        self.player.play(output_file)

        playback_time = (
            time.perf_counter()
            - playback_start
        )

        print("Done.")

        # -------------------------
        # 9. Latency report
        # -------------------------

        total_time = (
            time.perf_counter()
            - total_start
        )

        print()
        print("----- Latency -----")
        print(f"Recording:    {record_time:.2f}s")
        print(f"STT:          {stt_time:.2f}s")
        print(f"LLM:          {llm_time:.2f}s")

        if tool_time > 0:
            print(
                f"Tool:         {tool_time:.2f}s"
            )

        if final_llm_time > 0:
            print(
                f"Final LLM:    "
                f"{final_llm_time:.2f}s"
            )

        print(f"TTS:          {tts_time:.2f}s")
        print(
            f"Playback:     "
            f"{playback_time:.2f}s"
        )
        print(
            f"Total:        "
            f"{total_time:.2f}s"
        )
        print("-------------------")
        print()

        return True
## This is the main orchestration layer.
##
## Responsibility:
## Coordinate recording, STT, memory, LLM,
## tool execution, TTS, and playback.

import json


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
        # 1. Record
        # -------------------------

        audio_file = self.recorder.record()

        if audio_file is None:
            return False

        # -------------------------
        # 2. Speech -> Text
        # -------------------------

        text = self.stt.transcribe(audio_file)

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

        # -------------------------
        # 5. Execute requested tools
        # -------------------------

        if response_message.tool_calls:

            tool_outputs = []

            for tool_call in response_message.tool_calls:

                tool_name = (
                    tool_call.function.name
                )

                if tool_name not in self.tools:
                    raise RuntimeError(
                        f"Unknown tool requested: "
                        f"{tool_name}"
                    )

                # Parse arguments
                try:
                    arguments = json.loads(
                        tool_call.function.arguments
                    )
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Invalid arguments for tool "
                        f"'{tool_name}'."
                    ) from exc

                # Execute tool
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
            # 6. Build final-answer prompt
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
                        "Answer the user's latest question "
                        "using the tool result below.\n\n"
                        f"User question:\n{text}\n\n"
                        f"Tool result:\n{tool_result_text}\n\n"
                        "Do not call any tools. "
                        "Give only the concise final answer "
                        "that should be spoken to the user."
                    ),
                }
            ]

            # -------------------------
            # 7. Final answer generation
            # -------------------------

            response_message = self.llm.generate(
                final_messages
            )

        # -------------------------
        # 8. Final LLM response
        # -------------------------

        answer = response_message.content

        if not answer:
            raise RuntimeError(
                "LLM returned an empty response."
            )

        answer = answer.strip()

        # Store only the final answer in memory.
        self.memory.add_assistant_message(
            answer
        )

        print("AI:", answer)

        # -------------------------
        # 9. Text -> Speech
        # -------------------------

        output_file = self.tts.synthesize(
            answer
        )

        # -------------------------
        # 10. Play response
        # -------------------------

        print("Playing response...")

        self.player.play(output_file)

        print("Done.")

        return True
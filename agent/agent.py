## This is the main orchestration layer.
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
        # 4. Ask LLM
        # -------------------------

        print("Thinking...")

        messages = self.memory.get_messages()

        tool_schemas = [
            tool.schema()
            for tool in self.tools.values()
        ]

        response_message = self.llm.generate(
            messages,
            tools=tool_schemas,
        )

        # -------------------------
        # 5. Handle tool calls
        # -------------------------

        if response_message.tool_calls:

            tool_results = []

            for tool_call in response_message.tool_calls:

                tool_name = tool_call.function.name

                if tool_name not in self.tools:
                    raise RuntimeError(
                        f"Unknown tool requested: {tool_name}"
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

                tool_results.append(
                    {
                        "tool_call_id": tool_call.id,
                        "role": "tool",
                        "name": tool_name,
                        "content": result,
                    }
                )

            # -------------------------
            # Add assistant tool-call
            # -------------------------

            messages.append(
                {
                    "role": "assistant",
                    "content": response_message.content,
                    "tool_calls": [
                        {
                            "id": tool_call.id,
                            "type": "function",
                            "function": {
                                "name": tool_call.function.name,
                                "arguments": (
                                    tool_call.function.arguments
                                ),
                            },
                        }
                        for tool_call in response_message.tool_calls
                    ],
                }
            )

            # -------------------------
            # Add tool results
            # -------------------------

            messages.extend(tool_results)

            # -------------------------
            # Ask LLM for final answer
            # -------------------------

            response_message = self.llm.generate(
                messages,
                tools=tool_schemas,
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

        output_file = self.tts.synthesize(
            answer
        )

        # -------------------------
        # 8. Play response
        # -------------------------

        print("Playing response...")

        self.player.play(output_file)

        print("Done.")

        return True
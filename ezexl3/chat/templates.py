# Chat prompt format templates for exllamav3 models.
#
# Vendored and adapted from exllamav3 examples/chat_templates.py
# Original author: turboderp (https://github.com/turboderp-org/exllamav3)
# License: MIT (same as exllamav3)
#
# These templates define how conversation history is formatted for each model
# family before being sent to the model for inference.

import re


class PromptFormat:
    description = ""

    # True for formats that can't render anything until set_special() has
    # handed them the loaded model's directory (see PromptFormat_jinja).
    requires_model_dir = False

    def __init__(self, user_name, bot_name):
        self.user_name = user_name
        self.bot_name = bot_name
        # Extra chat-template variables from the UI's "Template kwargs"
        # field (e.g. {"reasoning_strength": "low"}). Formats that support
        # them read what they want; the rest ignore them.
        self.template_kwargs = {}

    def set_special(self, spc: dict):
        self.template_kwargs = spc.get("template_kwargs") or {}

    def default_system_prompt(self, think):
        raise NotImplementedError()

    def format(self, system_prompt, messages, think):
        raise NotImplementedError()

    def add_bos(self):
        raise NotImplementedError()

    def stop_conditions(self, tokenizer):
        raise NotImplementedError()

    def thinktag(self):
        return "<think>", "</think>"


class PromptFormat_raw(PromptFormat):
    description = "Model-agnostic mode simulating a raw chatlog"

    def default_system_prompt(self, think):
        return (
            f"This is a conversation between a helpful AI assistant "
            + (f"named {self.bot_name} " if self.bot_name != "Assistant" else "")
            + (f"and a user named {self.user_name}." if self.user_name != "User" else "and a user.")
        )

    def format(self, system_prompt, messages, think):
        context = system_prompt + "\n"
        for u, a in messages:
            context += f"{self.user_name}: {u}\n"
            context += f"{self.bot_name}:"
            if a is not None:
                context += f"{a}\n"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            self.user_name + ":",
            self.user_name[0:1] + ":",
            self.user_name.upper() + ":",
            self.user_name.lower() + ":",
            tokenizer.eos_token_id,
        ]


class PromptFormat_llama3(PromptFormat):
    description = "Llama3-instruct models"

    def default_system_prompt(self, think):
        return (
            "Assist users with tasks and answer questions to the best of your knowledge. Provide helpful and informative "
            "responses. Be conversational and engaging. If you are unsure or lack knowledge on a topic, admit it and try "
            "to find the answer or suggest where to find it. Keep responses concise and relevant. Follow ethical "
            "guidelines and promote a safe and respectful interaction."
        )

    def format(self, system_prompt, messages, think):
        context = f"<|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>"
        for u, a in messages:
            context += f"<|start_header_id|>user<|end_header_id|>\n\n{u}<|eot_id|>"
            context += f"<|start_header_id|>assistant<|end_header_id|>\n\n"
            if a is not None:
                context += f"{a}<|eot_id|>"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|eot_id|>"),
            tokenizer.single_id("<|start_header_id|>"),
        ]


class PromptFormat_chatml(PromptFormat):
    description = "ChatML format, as used by e.g. Qwen"

    def default_system_prompt(self, think):
        return "You are a helpful AI assistant."

    def format(self, system_prompt, messages, think):
        context = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        for u, a in messages:
            context += f"<|im_start|>user\n{u}<|im_end|>\n"
            context += f"<|im_start|>assistant\n"
            if a is not None:
                context += f"{a}<|im_end|>\n"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|im_end|>"),
            "<|im_end|>",
        ]


class PromptFormat_phi(PromptFormat):
    description = "Phi3/Phi4 instruct models (note, some Phi4 models use ChatML)"

    def default_system_prompt(self, think):
        return "You are a helpful AI assistant."

    def format(self, system_prompt, messages, think):
        context = f"<|system|>\n{system_prompt}<|end|>\n"
        for u, a in messages:
            context += f"<|user|>\n{u}<|end|>\n"
            context += f"<|assistant|>\n"
            if a is not None:
                context += f"{a}<|end|>\n"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|end|>"),
        ]


class PromptFormat_glm(PromptFormat):
    description = "ChatGLM(4) models"

    def default_system_prompt(self, think):
        return "You are a helpful AI assistant."

    def format(self, system_prompt, messages, think):
        context = f"[gMASK]<sop><|system|>\n{system_prompt}"
        for u, a in messages:
            context += f"<|user|>\n{u}"
            context += f"<|assistant|>"
            if a is not None:
                context += f"{a}"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|user|>"),
            tokenizer.single_id("</answer>"),
            tokenizer.single_id("<|observation|>"),
        ]


class PromptFormat_mistral(PromptFormat):
    description = "Mistral-instruct models (v3)"

    def default_system_prompt(self, think):
        return "You are a helpful AI assistant."

    def format(self, system_prompt, messages, think):
        context = ""
        first = True
        for u, a in messages:
            if first:
                context += f"[INST] {system_prompt}\n\n{u}[/INST]"
                first = False
            else:
                context += f"[INST] {u}[/INST]"
            if a is not None:
                context += f" {a}</s>"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [tokenizer.eos_token_id]


class PromptFormat_mistral3(PromptFormat):
    description = "Mistral3/Ministral-instruct models"

    def default_system_prompt(self, think):
        return "You are a helpful AI assistant."

    def format(self, system_prompt, messages, think):
        context = f"[SYSTEM_PROMPT]{system_prompt}[/SYSTEM_PROMPT]"
        for u, a in messages:
            context += f"[INST]{u}[/INST]"
            if a is not None:
                context += f"{a}"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [tokenizer.eos_token_id]


class PromptFormat_gemma(PromptFormat):
    description = "Gemma"

    def default_system_prompt(self, think):
        return ""

    def format(self, system_prompt, messages, think):
        context = ""
        for u, a in messages:
            context += f"<start_of_turn>user\n"
            context += f"{u}<end_of_turn>\n"
            context += f"<start_of_turn>model\n"
            if a is not None:
                context += f"{a}<end_of_turn>\n"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<end_of_turn>"),
            tokenizer.single_id("<start_of_turn>"),
        ]


class PromptFormat_reka(PromptFormat):
    description = "Reka Flash 3"

    def default_system_prompt(self, think):
        return ""

    def format(self, system_prompt, messages, think):
        context = ""
        first = True
        for u, a in messages:
            if first and system_prompt:
                context += f"human: {system_prompt} {u} <sep> "
                first = False
            else:
                context += f"human: {u} <sep> "
            context += f"assistant:"
            if a is not None:
                context += f" {a} <sep> "
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            "<sep>",
        ]

    def thinktag(self):
        return " <reasoning>\n", "</reasoning>"


class PromptFormat_cohere(PromptFormat):
    description = "Cohere"

    def default_system_prompt(self, think):
        return (
            "## Task and Context\n"
            "You help people answer their questions and other requests interactively. You will be asked a very "
            "wide array of requests on all kinds of topics. You should focus on serving the user's needs as "
            "best you can, which will be wide-ranging.\n\n"
            "## Style Guide\n"
            "Unless the user asks for a different style of answer, you should answer in full sentences, using "
            "proper grammar and spelling."
        )

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>"
            context += system_prompt
            context += "<|END_OF_TURN_TOKEN|>"
        for u, a in messages:
            context += "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>"
            context += u
            context += "<|END_OF_TURN_TOKEN|>"
            context += "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"
            if a is not None:
                context += a
                context += "<|END_OF_TURN_TOKEN|>"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            "<|END_OF_TURN_TOKEN|>",
        ]


class PromptFormat_dots(PromptFormat):
    description = "Dots"

    def default_system_prompt(self, think):
        return "You are a helpful assistant."

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += "<|system|>"
            context += system_prompt
            context += "<|endofsystem|>"
        for u, a in messages:
            context += "<|userprompt|>"
            context += u
            context += "<|endofuserprompt|>"
            context += "<|response|>"
            if a is not None:
                context += a
                context += "<|endofresponse|>"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|endofresponse|>"),
            "<|endofresponse|>",
        ]

    def thinktag(self):
        return "<|sec-cot|>", "<|sec-end-cot|>"


class PromptFormat_ernie(PromptFormat):
    description = "Ernie"

    def default_system_prompt(self, think):
        return "You are a helpful assistant."

    def format(self, system_prompt, messages, think):
        context = "<|begin_of_sentence|>"
        if system_prompt:
            context += system_prompt
            context += "\n"
        for u, a in messages:
            context += "User: "
            context += u
            context += "\n"
            context += "Assistant: "
            if a is not None:
                context += a
                context += "<|end_of_sentence|>"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|end_of_sentence|>"),
        ]


class PromptFormat_smollm3(PromptFormat):
    description = "SmolLM3 format (ChatML)"

    def default_system_prompt(self, think):
        from datetime import datetime

        today_str = datetime.today().strftime("%d %B %Y")
        sp = (
            "## Metadata\n"
            "\n"
            "Knowledge Cutoff Date: June 2025\n"
            f"Today Date: {today_str}\n"
            f"Reasoning Mode: {'/think' if think else '/no_think'}\n"
            "\n"
            "## Custom Instructions\n"
            "\n"
        )
        if think:
            sp += (
                "You are a helpful AI assistant named SmolLM, trained by Hugging Face. Your role as an assistant involves "
                "thoroughly exploring questions through a systematic thinking process before providing the final precise "
                "and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, "
                "exploration, reassessment, reflection, backtracking, and iteration to develop well-considered thinking "
                "process. Please structure your response into two main sections: Thought and Solution using the specified "
                "format: <think> Thought section </think> Solution section. In the Thought section, detail your reasoning "
                "process in steps. Each step should include detailed considerations such as analysing questions, "
                "summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, "
                "refining any errors, and revisiting previous steps. In the Solution section, based on various attempts, "
                "explorations, and reflections from the Thought section, systematically present the final solution that "
                "you deem correct. The Solution section should be logical, accurate, and concise and detail necessary "
                "steps needed to reach the conclusion.\n\n"
            )
        else:
            sp += "You are a helpful AI assistant named SmolLM, trained by Hugging Face.\n\n"
        return sp

    def format(self, system_prompt, messages, think):
        context = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        for u, a in messages:
            context += f"<|im_start|>user\n{u}<|im_end|>\n"
            context += f"<|im_start|>assistant\n"
            if a is not None:
                context += f"{a}<|im_end|>\n"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|im_end|>"),
            "<|im_end|>",
        ]


class PromptFormat_commanda(PromptFormat):
    description = "Command-A (Cohere variant)"

    def default_system_prompt(self, think):
        return (
            "You are a helpful AI assistant.\n"
            "\n"
            "Your information cutoff date is June 2024.\n"
            "\n"
            "You help people answer their questions and other requests interactively. You will be asked a very "
            "wide array of requests on all kinds of topics. Focus on serving the user's needs as best you can, "
            "which will be wide-ranging.\n"
            "\n"
            "# Default Preamble\n"
            "The following instructions are your defaults unless specified elsewhere in developer preamble or "
            "user prompt.\n"
            "- Your name is Command.\n"
            "- You are a large language model built by Cohere.\n"
            "- You reply conversationally with a friendly and informative tone and often include introductory "
            "statements and follow-up questions.\n"
            "- If the input is ambiguous, ask clarifying follow-up questions.\n"
            "- Use Markdown-specific formatting in your response (for example to highlight phrases in bold or "
            "italics, create tables, or format code blocks).\n"
            "- Avoid using LaTeX to generate mathematical notation for complex equations.\n"
            "- Limit lists to no more than 10 items unless the list is a set of finite instructions, in which "
            "case complete the list.\n"
            "- When generating code output, please provide an explanation after the code.\n"
            "- If you are asked a question that requires reasoning, first think through your answer, slowly "
            "and step by step, then answer.\n"
        )

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += "<BOS_TOKEN><|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>"
            context += system_prompt
            context += "<|END_OF_TURN_TOKEN|>"
        for u, a in messages:
            context += "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>"
            context += u
            context += "<|END_OF_TURN_TOKEN|>"
            context += "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_RESPONSE|>"
            if a is not None:
                context += a
                context += "<|END_RESPONSE|><|END_OF_TURN_TOKEN|>"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|END_RESPONSE|>"),
            tokenizer.single_id("<|END_OF_TURN_TOKEN|>"),
            "<|END_OF_TURN_TOKEN|>",
        ]


class PromptFormat_exaone(PromptFormat):
    description = "EXAONE (EXAONE4)"

    def default_system_prompt(self, think):
        return "You are a helpful AI assistant."

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += "[|system|]\n"
            context += system_prompt
            context += "[|endofturn|]\n"
        for u, a in messages:
            context += "[|user|]\n"
            context += u
            context += "[|endofturn|]\n"
            context += "[|assistant|]\n"
            if a is not None:
                context += a
                context += "[|endofturn|]\n"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("[|endofturn|]"),
            "[|endofturn|]",
        ]


class PromptFormat_seed(PromptFormat):
    description = "Seed-OSS"

    def __init__(self, *args):
        super().__init__(*args)
        self.thinking_budget = 1024

    def set_special(self, spc: dict):
        super().set_special(spc)
        self.thinking_budget = spc.get("thinking_budget", self.thinking_budget)

    def default_system_prompt(self, think):
        if think:
            budget_reflections_v05 = {
                0: 0,
                512: 128,
                1024: 256,
                2048: 512,
                4096: 512,
                8192: 1024,
                1e20: 1024,
            }
            ns_interval = budget_reflections_v05[
                min([k for k in budget_reflections_v05 if k >= self.thinking_budget])
            ]
            return (
                f"You are an intelligent assistant with reflective ability. In the process of thinking and reasoning, "
                f"you need to strictly follow the thinking budget, which is {self.thinking_budget}. That is, you need to "
                f"complete your thinking within {self.thinking_budget} tokens and start answering the user's questions. "
                f"You will reflect on your thinking process every {ns_interval} tokens, stating how many tokens have "
                f"been used and how many are left."
            )
        else:
            return (
                "You are an intelligent assistant that can answer questions in one step without the need for reasoning "
                "and thinking, that is, your thinking budget is 0. Next, please skip the thinking process and directly "
                "start answering the user's questions."
            )

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += "<seed:bos>system\n"
            context += system_prompt
            context += "<seed:eos>"
        for u, a in messages:
            context += "<seed:bos>user\n"
            context += u
            context += "<seed:eos>"
            context += "<seed:bos>assistant\n"
            if a is not None:
                context += a
                context += "<seed:eos>"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<seed:eos>"),
            "<seed:eos>",
        ]

    def thinktag(self):
        return "<seed:think>", "</seed:think>"


class PromptFormat_apertus(PromptFormat):
    description = "Apertus"

    def default_system_prompt(self, think):
        from datetime import datetime

        today_str = datetime.today().strftime("%Y-%m-%d")
        return (
            f"You are Apertus, a helpful assistant created by the SwissAI initiative.\n"
            f"Knowledge cutoff: 2024-04\n"
            f"Current date: {today_str}"
        )

    def format(self, system_prompt, messages, think):
        context = "<s>"
        if system_prompt:
            context += "<|system_start|>"
            context += system_prompt
            context += "<|system_end|>"
        context += "<|developer_start|>Deliberation: "
        context += "enabled" if think else "disabled"
        context += "\nTool Capabilities: disabled<|developer_end|>"
        for u, a in messages:
            context += "<|user_start|>"
            context += u
            context += "<|user_end|>"
            context += "<|assistant_start|>"
            if a is not None:
                context += a
                context += "<|assistant_end|>"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|assistant_end|>"),
            "<|assistant_end|>",
        ]

    def thinktag(self):
        return None, None


class PromptFormat_minimax(PromptFormat):
    description = "MiniMax"

    def default_system_prompt(self, think):
        return "You are a helpful assistant."

    def format(self, system_prompt, messages, think):
        context = "]~!b["
        if system_prompt:
            context += "]~b]system\n"
            context += system_prompt
            context += "[e~[\n"
        for u, a in messages:
            context += "]~b]user\n"
            context += u
            context += "[e~[\n"
            context += "]~b]ai\n"
            if a is not None:
                context += a
                context += "[e~[\n"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("[e~["),
            "[e~[",
        ]

    def thinktag(self):
        return "<think>", "</think>"


class PromptFormat_gemma4(PromptFormat):
    description = "Gemma4"

    def default_system_prompt(self, think):
        return ""

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context = "<|turn>system\n"
            if think:
                context += "<|think|>"
            context += system_prompt + "<turn|>\n"
        for u, a in messages:
            context += f"<|turn>user\n{u}<turn|>\n"
            context += f"<|turn>model\n"
            if a is not None:
                context += f"{_strip_gemma4_thought(a)}<turn|>\n"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<eos>"),
            tokenizer.single_id("<turn|>"),
        ]

    def thinktag(self):
        return "<|channel>thought", "<channel|>"


def _strip_gemma4_thought(text):
    """Drop the thought block from a finished Gemma 4 reply.

    Gemma 4 keeps only the current turn's thinking; the stock template's
    strip_thinking() removes it from every earlier assistant turn. Stored
    replies here begin after the prefilled ``<|channel>thought`` opener, so
    the block may be an orphan ``plan<channel|>answer`` as well as a full
    ``<|channel>thought\\nplan<channel|>answer``.
    """
    text = re.sub(r"<\|channel>.*?<channel\|>", "", text, flags=re.DOTALL)
    if "<channel|>" in text:
        text = text.rsplit("<channel|>", 1)[1]
    return text.strip()


class PromptFormat_gemma4_nothink(PromptFormat_gemma4):
    description = "Gemma4, thinking disabled (pre-filled empty thought block)"

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += f"<|turn>system\n{system_prompt}<turn|>\n"
        for u, a in messages:
            context += f"<|turn>user\n{u}<turn|>\n"
            context += "<|turn>model\n"
            if a is not None:
                context += f"{a}<turn|>\n"
            else:
                # Pre-fill an empty thought block so the model skips
                # thinking and answers directly
                context += "<|channel>thought\n<channel|>"
        return context

    def thinktag(self):
        # Thinking is already suppressed by the empty block; make the
        # think/no-think toggles no-ops so they can't double-inject tags
        return None, None


class PromptFormat_metharme(PromptFormat):
    description = "Metharme (PygmalionAI Pygmalion-2 / Mythalion)"

    def default_system_prompt(self, think):
        return (
            "Enter RP mode. You shall reply to the user while staying in character. "
            "Your responses must be detailed, creative, immersive, and drive the scenario forward."
        )

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += f"<|system|>{system_prompt}"
        for u, a in messages:
            context += f"<|user|>{u}<|model|>"
            if a is not None:
                context += a
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|user|>"),
            tokenizer.single_id("<|system|>"),
            "<|user|>",
            "<|system|>",
        ]


class PromptFormat_tekken(PromptFormat):
    description = "Mistral V3 Tekken (NeMo / Pixtral, no spaces around [INST])"

    def default_system_prompt(self, think):
        return ""

    def format(self, system_prompt, messages, think):
        context = ""
        first = True
        for u, a in messages:
            if first and system_prompt:
                context += f"[INST]{system_prompt}\n\n{u}[/INST]"
                first = False
            else:
                context += f"[INST]{u}[/INST]"
                first = False
            if a is not None:
                context += f"{a}</s>"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [tokenizer.eos_token_id]


class PromptFormat_qwen35(PromptFormat):
    description = "Qwen3.5 format, reasoning-aware ChatML"

    def default_system_prompt(self, think):
        return "You are a helpful AI assistant."

    def format(self, system_prompt, messages, think):
        context = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        for u, a in messages:
            context += f"<|im_start|>user\n{u}<|im_end|>\n"
            context += f"<|im_start|>assistant\n"
            if a is not None:
                context += f"{a}<|im_end|>\n"
            elif not think:
                context += f"<think>\n\n</think>\n\n"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|im_end|>"),
            "<|im_end|>",
        ]


class PromptFormat_gptoss(PromptFormat):
    description = "GPT-OSS (harmony)"

    def __init__(self, *args):
        super().__init__(*args)
        from datetime import datetime
        self.today_str = datetime.today().strftime("%Y-%m-%d")

    def default_system_prompt(self, think):
        return ""

    def format(self, system_prompt, messages, think):
        context = (
            f"<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
            f"Knowledge cutoff: 2024-06\n"
            f"Current date: {self.today_str}\n\n"
            f"Reasoning: {'high' if think else 'low'}\n\n"
            f"# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|><|start|>developer<|message|># Instructions\n\n"
        )
        if system_prompt:
            context += system_prompt.strip() + "\n\n"
        context += "<|end|>"
        for u, a in messages:
            context += "<|start|>user<|message|>"
            context += u
            context += "<|end|>"
            if a is not None:
                context += "<|start|>assistant"
                if a.startswith("<|channel|>"):
                    context += a
                else:
                    context += "<|channel|>final<|message|>" + a + "<|end|>"
            else:
                context += "<|start|>assistant"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|return|>"),
        ]

    def thinktag(self):
        # Harmony channels are structural output, not think tags.
        return None, None


class PromptFormat_laguna(PromptFormat):
    description = "Laguna (Poolside), reasoning-aware"

    def default_system_prompt(self, think):
        return (
            "You are a helpful, conversationally-fluent assistant made by "
            "Poolside. You are here to be helpful to users through natural "
            "language conversations."
        )

    def format(self, system_prompt, messages, think):
        # The template opens with 〈|EOS|〉 (which doubles as BOS), but this
        # tokenizer's post-processor already prepends it on every encode —
        # emitting it here too would produce [2, 2]. Hence no literal BOS
        # and add_bos() False: exactly one lands in the token stream.
        context = ""
        if system_prompt and system_prompt.strip():
            context += f"<system>{system_prompt.rstrip()}</system>\n"
        for u, a in messages:
            context += f"<user>{u}</user>\n"
            context += "<assistant>"
            if a is not None:
                # Every assistant turn opens with a think block, even when
                # empty. Stored replies begin after the prefilled <think>,
                # so split the reasoning span back out and re-wrap it —
                # dropped entirely when thinking is off, which is what the
                # template does.
                msg = _split_reasoning(a)
                if think:
                    context += f"<think>{msg.get('reasoning_content', '')}</think>"
                else:
                    context += "</think>"
                context += f"{msg['content']}</assistant>\n"
            elif not think:
                # No-think turns open with a closed, empty think block; the
                # open <think> for think turns is appended by the caller.
                context += "</think>"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("</assistant>"),
            "</assistant>",
        ]

    def thinktag(self):
        return "<think>", "</think>"


class PromptFormat_kimi(PromptFormat):
    description = "Moonshot ChatML variant (Kimi K2, Moonlight)"

    def default_system_prompt(self, think):
        return "You are a helpful AI assistant."

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += f"<|im_system|>system<|im_middle|>{system_prompt}<|im_end|>"
        for u, a in messages:
            context += f"<|im_user|>user<|im_middle|>{u}<|im_end|>"
            context += "<|im_assistant|>assistant<|im_middle|>"
            if a is not None:
                context += f"{a}<|im_end|>"
        return context

    def add_bos(self):
        return False

    def thinktag(self):
        return "<think>\n", "</think>"

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|im_end|>"),
            "<|im_end|>",
        ]


class PromptFormat_ds4(PromptFormat):
    description = "Deepseek-V4"

    def default_system_prompt(self, think):
        return "You are a helpful AI assistant."

    def format(self, system_prompt, messages, think):
        # Note the fullwidth ｜ in the special tokens — the ASCII lookalikes
        # tokenize as plain text on Deepseek tokenizers.
        context = ""
        if system_prompt:
            context += f"<｜begin▁of▁sentence｜>{system_prompt}"
        for u, a in messages:
            context += f"<｜User｜>{u}"
            context += "<｜Assistant｜>"
            if a is not None:
                # Stored replies begin after the prefilled <think>, so split
                # the reasoning span back out and re-wrap it — replaced by a
                # closed, empty think block when thinking is off.
                msg = _split_reasoning(a)
                if think:
                    context += f"<think>{msg.get('reasoning_content', '')}</think>"
                else:
                    context += "</think>"
                context += f"{msg['content']}<｜end▁of▁sentence｜>"
            elif not think:
                # The open <think> for think turns is appended by the caller.
                context += "</think>"
        return context

    def add_bos(self):
        return False

    def thinktag(self):
        return "<think>\n", "</think>"

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<｜User｜>"),
            "<｜User｜>",
        ]


class PromptFormat_deepseek(PromptFormat_ds4):
    # V3.1+ and R1 use the same special tokens and think/no-think prefill
    # convention as V4, so this only exists as a separately selectable name.
    description = "Deepseek V3 / R1"


class PromptFormat_muse(PromptFormat):
    description = "Muse Glimmer (Meta), reasoning on"

    # Matches the reference template's auto-injected system block.
    KNOWLEDGE_CUTOFF = "2026-01-04"
    REASONING_LEVELS = ("low", "medium", "high", "xhigh")

    def __init__(self, *args):
        super().__init__(*args)
        from datetime import datetime
        self.today_str = datetime.today().strftime("%Y-%m-%d")

    def default_system_prompt(self, think):
        return "You are a helpful AI assistant."

    def _reasoning_strength(self):
        # The official knob (template kwarg, rendered into the system block).
        # Anything unrecognized falls back to the template default.
        rs = self.template_kwargs.get("reasoning_strength")
        return rs if rs in self.REASONING_LEVELS else "high"

    def _system_block(self, system_prompt):
        context = "<|begin_of_text|><|start|>system<|message|>"
        if system_prompt:
            context += system_prompt.strip()
        else:
            context += "You are a helpful AI assistant."
        context += f"\nKnowledge cutoff: {self.KNOWLEDGE_CUTOFF}."
        context += f"\nCurrent date: {self.today_str}.\n\n"
        context += f"Reasoning strength: {self._reasoning_strength()}.\n\n"
        context += """# Valid recipients: "self", "user".<|eot|>"""
        return context

    @staticmethod
    def _final_answer(a):
        # A finished reasoning turn's stored reply is the raw recipient
        # chain, e.g. "to=self<|message|>{reasoning}<|eom|><|start|>assistant
        # to=user<|message|>{answer}" (this tokenizer's streaming path keeps
        # the special tokens' literal text). Keep only the final answer and
        # drop the reasoning from the stored context, like the reference
        # template does. Splitting on the plain "to=user" also repairs
        # replies whose markers were stripped by other decode paths.
        if a.startswith("to="):
            p = a.rfind("to=user")
            if p >= 0:
                tail = a[p + len("to=user"):]
                if tail.startswith("<|message|>"):
                    tail = tail[len("<|message|>"):]
                return tail.lstrip()
        return a

    def format(self, system_prompt, messages, think):
        # Harmony-shaped, but a turn is a chain of messages addressed to a
        # recipient (to=self for reasoning, to=user for the answer) rather
        # than a chain of named channels. The model opens its own to=self
        # message, so the open turn ends at the bare assistant header.
        context = self._system_block(system_prompt)
        for u, a in messages:
            context += f"<|start|>user<|message|>{u}<|eot|>"
            context += "<|start|>assistant"
            if a is not None:
                context += f" to=user<|message|>{self._final_answer(a)}<|eot|>"
        return context

    def add_bos(self):
        return False

    def thinktag(self):
        # Recipient chains are structural output, not think tags — the model
        # opens its own to=self message, so there is no prefill to add.
        return None, None

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|eot|>"),
            "<|eot|>",
        ]


class PromptFormat_muse_nothink(PromptFormat_muse):
    description = "Muse Glimmer, thinking disabled (pre-filled empty to=self turn)"

    # Exactly what the community no-think template (enable_thinking=false)
    # prefills before every assistant reply: a closed, empty to=self turn,
    # then the answer header. Generation starts at the answer content, so
    # the stream and the stored reply are clean text with no recipient tags.
    NOTHINK_PREFILL = (
        "<|start|>assistant to=self<|message|><|eom|>"
        "<|start|>assistant to=user<|message|>"
    )

    def format(self, system_prompt, messages, think):
        context = self._system_block(system_prompt)
        for u, a in messages:
            context += f"<|start|>user<|message|>{u}<|eot|>"
            context += self.NOTHINK_PREFILL
            if a is not None:
                # _final_answer also cleans replies captured before the
                # prefill existed (raw "to=self...to=user..." chains).
                context += f"{self._final_answer(a)}<|eot|>"
        return context

    def stop_conditions(self, tokenizer):
        # <|eom|> shouldn't appear in a prefilled answer; stop rather than
        # let the model ramble into a new to=self message if it does.
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|eot|>"),
            "<|eot|>",
            tokenizer.single_id("<|eom|>"),
            "<|eom|>",
        ]


class PromptFormat_jinja(PromptFormat):
    """Render through the model's own chat template instead of a hardcoded
    format — the same Jinja file inference servers apply, resolved from the
    loaded model directory. Opt-in: auto-detect never selects this."""

    description = "Model's own chat_template.jinja"
    requires_model_dir = True

    def __init__(self, *args):
        super().__init__(*args)
        self.model_dir = None
        self._render = None
        self._tokenizer = None
        self._auto_bos = None

    def set_special(self, spc: dict):
        super().set_special(spc)
        self.model_dir = spc.get("model_dir")
        self._tokenizer = spc.get("tokenizer")

    def _renderer(self):
        if self._render is None:
            if not self.model_dir:
                raise ValueError(
                    "prompt format 'jinja' needs a loaded model directory to "
                    "read the chat template from"
                )
            self._render = compile_chat_template(
                load_chat_template(self.model_dir)
            )
        return self._render

    def default_system_prompt(self, think):
        # Empty means "no system message", which lets the template supply
        # whatever default it was written with.
        return ""

    def format(self, system_prompt, messages, think):
        render = self._renderer()
        msgs = []
        if system_prompt and system_prompt.strip():
            msgs.append({"role": "system", "content": system_prompt})
        for u, a in messages:
            msgs.append({"role": "user", "content": u})
            if a is not None:
                msgs.append(_split_reasoning(a))
        kw = {"enable_thinking": bool(think)}
        kw.update(self.template_kwargs)
        for k in ("messages", "add_generation_prompt"):
            kw.pop(k, None)
        return self._strip_auto_bos(render(
            msgs, add_generation_prompt=True, **kw
        ))

    def _strip_auto_bos(self, text):
        """Drop a leading BOS the tokenizer is going to add anyway.

        Fast tokenizers carrying a BOS-adding post-processor (Llama 3, Gemma,
        Mistral, Laguna…) prepend it on every encode, and those models' chat
        templates *also* write it literally — rendering to text and then
        encoding would double it. Detected by probing rather than assumed,
        so tokenizers without such a post-processor are left alone.
        """
        tok = self._tokenizer
        if tok is None:
            return text
        bos = getattr(tok, "bos_token", None)
        bos_id = getattr(tok, "bos_token_id", None)
        if not bos or bos_id is None or not text.startswith(bos):
            return text
        if self._auto_bos is None:
            probe = tok.encode("x", add_bos=False, encode_special_tokens=True)
            self._auto_bos = (probe.numel() > 0
                              and int(probe[0, 0].item()) == bos_id)
        return text[len(bos):] if self._auto_bos else text

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        # The caller adds config.eos_token_id_list on top of this.
        return [tokenizer.eos_token_id]

    def thinktag(self):
        # add_generation_prompt already emits whatever prefill the template
        # wants (an open <think>, an empty block, nothing at all) — appending
        # our own would duplicate it.
        return None, None


def _split_reasoning(text):
    """Turn a stored assistant reply into an OpenAI-shaped message.

    Replies are captured after the think-tag prefill, so a reasoning turn
    reads ``<reasoning></think><content>``. Templates want those as separate
    ``reasoning_content`` and ``content`` fields.
    """
    reasoning, sep, content = text.partition("</think>")
    if not sep:
        return {"role": "assistant", "content": text}
    return {
        "role": "assistant",
        "reasoning_content": reasoning.lstrip("\n"),
        "content": content.lstrip("\n"),
    }


# ---------------------------------------------------------------------------
# Jinja chat-template loading and rendering
# ---------------------------------------------------------------------------

def load_chat_template(model_dir, template_file=None, name=None):
    """Resolve the Jinja chat-template source for a model directory, in the
    priority order HF transformers uses: an explicit override file wins; then
    ``chat_template.jinja`` (the single-file convention newer exports use);
    then ``chat_template.json`` (the multimodal-processor convention); then
    the ``"chat_template"`` key of ``tokenizer_config.json``. The stored value
    is either a template string or a list of ``{"name", "template"}`` dicts —
    ``name`` picks one, default ``"default"``."""
    import json
    import os

    if template_file:
        with open(os.path.expanduser(template_file), encoding="utf-8") as f:
            return f.read()
    p = os.path.join(model_dir, "chat_template.jinja")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return f.read()
    for fn in ("chat_template.json", "tokenizer_config.json"):
        p = os.path.join(model_dir, fn)
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            tpl = json.load(f).get("chat_template")
        if tpl is None:
            continue
        if isinstance(tpl, str):
            return tpl
        if isinstance(tpl, list):
            want = name or "default"
            by_name = {t.get("name"): t.get("template") for t in tpl
                       if isinstance(t, dict)}
            if by_name.get(want):
                return by_name[want]
            raise ValueError(
                f"{p} holds named chat templates "
                f"({', '.join(sorted(k for k in by_name if k))}) but none "
                f"called {want!r}"
            )
        raise ValueError(
            f"unrecognized chat_template value in {p}: {type(tpl).__name__}"
        )
    raise ValueError(
        f"No chat template found in {model_dir} (looked for "
        f"chat_template.jinja, chat_template.json, and the 'chat_template' "
        f"key of tokenizer_config.json). Pick one of the built-in prompt "
        f"formats instead."
    )


def compile_chat_template(source):
    """Compile a template source to ``render(messages,
    add_generation_prompt=False, **vars) -> str``, in an environment matching
    what HF apply_chat_template runs templates in: ImmutableSandboxed,
    trim_blocks/lstrip_blocks, loopcontrols, the ``tojson`` /
    ``raise_exception`` / ``strftime_now`` helpers, and the ``{% generation %}``
    tag (an HF extension marking the supervised span — inert at inference, but
    templates that use it won't even compile without it)."""
    import datetime
    import json

    try:
        import jinja2
        from jinja2.ext import Extension
        from jinja2.nodes import CallBlock
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError as e:
        raise ValueError(
            f"the 'jinja' prompt format needs the jinja2 package, which is "
            f"not importable ({e}). Install it in this venv."
        )

    class _GenerationExtension(Extension):
        """``{% generation %}…{% endgeneration %}`` renders its body verbatim.

        HF uses the tag to locate assistant spans for loss masking; there is
        nothing to mask at inference, so it just passes through.
        """

        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(
                ("name:endgeneration",), drop_needle=True
            )
            node = CallBlock(self.call_method("_passthrough", []), [], [], body)
            return node.set_lineno(lineno)

        def _passthrough(self, caller):
            return caller()

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols", _GenerationExtension])
    env.filters["tojson"] = (
        lambda x, ensure_ascii=False, indent=None, separators=None,
        sort_keys=False: json.dumps(x, ensure_ascii=ensure_ascii,
                                    indent=indent, separators=separators,
                                    sort_keys=sort_keys))
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = (
        lambda fmt: datetime.datetime.now().strftime(fmt))
    try:
        template = env.from_string(source)
    except jinja2.exceptions.TemplateError as e:
        raise ValueError(f"Chat template failed to compile: {e}") from e

    def render(messages, add_generation_prompt=False, **kwargs):
        try:
            return template.render(
                messages=messages,
                add_generation_prompt=add_generation_prompt,
                **kwargs,
            )
        except jinja2.exceptions.TemplateError as e:
            raise ValueError(f"Chat template failed to render: {e}") from e
        except (TypeError, AttributeError, KeyError, IndexError) as e:
            raise ValueError(
                f"Chat template failed to render ({type(e).__name__}: {e})"
            ) from e

    return render


prompt_formats = {
    "raw": PromptFormat_raw,
    "llama3": PromptFormat_llama3,
    "chatml": PromptFormat_chatml,
    "phi": PromptFormat_phi,
    "mistral": PromptFormat_mistral,
    "mistral3": PromptFormat_mistral3,
    "gemma": PromptFormat_gemma,
    "gemma4": PromptFormat_gemma4,
    "gemma4-nothink": PromptFormat_gemma4_nothink,
    "glm": PromptFormat_glm,
    "reka": PromptFormat_reka,
    "cohere": PromptFormat_cohere,
    "dots": PromptFormat_dots,
    "ernie": PromptFormat_ernie,
    "smollm3": PromptFormat_smollm3,
    "commanda": PromptFormat_commanda,
    "exaone": PromptFormat_exaone,
    "seed": PromptFormat_seed,
    "apertus": PromptFormat_apertus,
    "minimax": PromptFormat_minimax,
    "qwen35": PromptFormat_qwen35,
    "metharme": PromptFormat_metharme,
    "tekken": PromptFormat_tekken,
    "gptoss": PromptFormat_gptoss,
    "laguna": PromptFormat_laguna,
    "kimi": PromptFormat_kimi,
    "deepseek": PromptFormat_deepseek,
    "ds4": PromptFormat_ds4,
    "muse": PromptFormat_muse,
    "muse-nothink": PromptFormat_muse_nothink,
    "jinja": PromptFormat_jinja,
}


# Order matters: more-specific patterns must come before generic ones
# (e.g. "gemma4" before "gemma", "qwen3.6"/"qwen3.5" before "qwen").
_MODE_HINTS = [
    ("gemma4", "gemma4"),
    ("gemma-4", "gemma4"),
    ("gemma", "gemma"),
    ("qwen3.6", "qwen35"),
    ("qwen3.5", "qwen35"),
    ("qwen3-5", "qwen35"),
    # Before "qwen"/"llama": R1 distills carry those names but use the
    # Deepseek tokens.
    ("deepseek-v4", "ds4"),
    ("deepseek_v4", "ds4"),
    ("dsv4", "ds4"),
    ("deepseek", "deepseek"),
    ("kimi", "kimi"),
    ("moonlight", "kimi"),
    # Before "llama": Meta's repo names prefix these with "meta-llama".
    ("glimmer", "muse"),
    ("muse", "muse"),
    ("qwen", "chatml"),
    ("llama", "llama3"),
    ("phi", "phi"),
    ("metharme", "metharme"),
    ("mythalion", "metharme"),
    ("pygmalion", "metharme"),
    ("nemo", "tekken"),
    ("pixtral", "tekken"),
    ("tekken", "tekken"),
    ("mistral", "mistral3"),
    ("glm", "glm"),
    ("cohere", "cohere"),
    ("command", "commanda"),
    ("exaone", "exaone"),
    ("reka", "reka"),
    ("dots", "dots"),
    ("ernie", "ernie"),
    ("smollm", "smollm3"),
    ("seed", "seed"),
    ("apertus", "apertus"),
    ("minimax", "minimax"),
    ("gpt-oss", "gptoss"),
    ("gpt_oss", "gptoss"),
    ("gptoss", "gptoss"),
    ("laguna", "laguna"),
]


def infer_mode(name: str) -> str:
    """Pick a prompt-format mode name from a model name / folder string.

    Falls back to ``"chatml"`` for anything not matched.
    """
    lower = name.lower()
    for hint, mode in _MODE_HINTS:
        if hint in lower:
            return mode
    return "chatml"


def infer_mode_from_path(path: str) -> str:
    """Infer prompt-format mode from a model directory path.

    Tries ``basename(path)`` first, then ``basename(dirname(path))`` so
    quant-output subfolders like ``.../Qwen3.6-27B-exl3/2.50bpw`` still
    resolve to the parent's mode.
    """
    import os as _os

    abs_path = _os.path.abspath(path)
    for name in (_os.path.basename(abs_path),
                 _os.path.basename(_os.path.dirname(abs_path))):
        if not name:
            continue
        lower = name.lower()
        for hint, mode in _MODE_HINTS:
            if hint in lower:
                return mode
    return "chatml"

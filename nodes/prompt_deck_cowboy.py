"""
PromptDeckCowboy - a list of prompts held in one text, split by ===== lines.

The node itself only cleans up the text: every line that is just ===== becomes a
split, blank lines around each prompt go, and the prompts are joined again with
"\n=====\n", the exact split the chain nodes and the RegexExtract per-clip pick use.
The numbered buttons, the count and the edit window live in js/prompt_deck_cowboy.js.
"""

SPLIT = "\n=====\n"


def split_prompts(text):
    parts = [[]]
    for line in text.splitlines():
        if line.strip() == "=====":
            parts.append([])
        else:
            parts[-1].append(line)
    return ["\n".join(p).strip() for p in parts]


class PromptDeckCowboy:
    CATEGORY = "Trent/Text"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompts",)
    FUNCTION = "deck"
    DESCRIPTION = ("Holds one prompt per clip. Click a numbered button to edit that prompt in a window, "
                   "or switch to Text to write them all in one box, split by lines of =====.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompts": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "All prompts in one text, split by a line with only =====.",
                }),
            },
        }

    def deck(self, prompts):
        return (SPLIT.join(split_prompts(prompts)),)


NODE_CLASS_MAPPINGS = {"PromptDeckCowboy": PromptDeckCowboy}
NODE_DISPLAY_NAME_MAPPINGS = {"PromptDeckCowboy": "Prompt Deck Cowboy"}

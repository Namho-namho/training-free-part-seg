"""§12 프롬프트 모음 (tfe_gpu1 MG, tfe_gpu3 fmt·HDR·VT·SEL 그대로 옮김)."""
import re
MG = """Below are lessons about which candidate region answers an instruction, all for the same kind of action ({cat}).
{lessons}
1) Group lessons that give the SAME cue the SAME recommended kind of candidate (for example both recommend the whole object, or both recommend a specific small part). Lessons recommending different kinds must be in different groups. Every lesson must appear in exactly one group; a group may have one lesson. For a group of two or more lessons, write one merged lesson (at most 32 words, no specific object names) that keeps every condition the members mention.
2) List every pair of lessons that recommend opposite or incompatible kinds of candidate for similar cues, with a short reason.
You may not delete any lesson.
Answer in JSON: {{"groups": [{{"members": [lesson numbers], "text": "..."}}], "conflicts": [{{"a": lesson number, "b": lesson number, "why": "..."}}]}}"""
def fmt(d, s):
    if s == "a": return re.sub(r"^(C\d+): from .*?\. (?=Area )", r"\1: ", d)
    return re.sub(r' "[^"]*"', "", d)
HDR = {"a": "Candidate regions for this instruction (size and position relative to the object, and relations to other candidates):",
       "c": "Candidate regions for this instruction (the kind of method that produced each one, its size and position relative to the object, and its relations to other candidates):"}
VT = """Instruction: {instr}
{hdr}
{table}
Lessons learned from other images:
{lessons}
For each lesson, first decide whether its condition applies to this instruction: the action, body part, manner of contact or purpose that the lesson mentions must actually be present in this instruction. A lesson that names a specific manner (for example a particular way of holding) applies only if the instruction mentions that manner.
If it applies, give the single candidate that following the lesson would make you choose.
Answer in JSON: {{"votes": [{{"lesson": <lesson number>, "applies": true or false, "choice": "C<id>" or null}}]}}"""
SEL = """Instruction: {instr}
{hdr}
{table}
{lessons}Choose the single candidate region that best answers the instruction.
Answer only in JSON, with no explanation: {{"choice": "C<id>"}}"""

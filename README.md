# chat-classifier

A small classifier that runs in a study participant's browser and labels each user message of a chat with three category sets from Chatterji et al. (2025), "How People Use ChatGPT" (NBER w34255): work or not, Asking/Doing/Expressing, and the paper's 7 topic groups. Only the labels leave the browser. It exists to show which chatbot the AI-Extension study's participants use for which kinds of task.

Status: building the labelling pipeline (issue #1). Design: `docs/superpowers/specs/2026-11-30-chat-classifier-design.md`. Plan: `docs/superpowers/plans/2026-11-30-labelling-pipeline.md`.

Credits: real chats come from WildChat-1M (Zhao et al. 2024, `allenai/WildChat-1M`, ODC-BY). The labelling prompts are Appendix A of Chatterji et al. (2025), used verbatim.

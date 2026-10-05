# Stewart's Hermes team

This optional skill and its role templates configure six personal agents on Stewart's existing Hermes installation. It adds no core tools or services.

The runtime installation uses the default profile as Chief of Staff, reuses researcher, and adds career, relocation, life-admin and engineer. Each has an independent canonical Bot Chat, role instructions and a private TEAM_CONTEXT.md seeded from relevant sessions. The main profile keeps its existing messaging channels and model. New profiles inherit the main model through Hermes's native create flow and use shared root OAuth without duplicated refresh tokens.

`references/` contains role instructions and the common working agreement. `templates/task.md` is the durable task record. `scripts/handoff.py` connects ordinary phone chats to the existing native Bot Mode delivery runner, including sender attribution, target environment, live-session admission and locking. In the installed skill, `@ROOT@` is replaced with the actual Hermes root and `@PYTHON@` with its Python executable. Source files retain placeholders; they contain no copied session transcripts, credentials or private case details.

The runtime `team/manifest.json` records profile locations, context paths, canonical chat IDs and the pre-install backup. Private task records and dated context stay outside this repository. No schedules are created by this package. Permission rules in prompts are behavioral instructions, not an operating-system sandbox.

Validate through native `profiles.list`, canonical chat resolution, profile-local context reads and a real bounded handoff. Existing conversations retain their cached prompts: load the team skill explicitly or start a new session to use updated instructions without deleting history.

# Marti on Teams: setup

Post a question in a Teams channel and Marti (the agent in `.claude/agents/marti.md`) answers
in the message's thread, with the same rules as in the terminal: sources and dates on every
number, questions before assumptions.

```
Teams channel ──Flow 1──> OneDrive  MartiBot/inbox/<id>.json
                                         │  (OneDrive sync)
                          desk PC: python -m LNGDesk.teams_bot run
                          Claude Agent SDK + marti.md, Bloomberg, Spark, Platts
                                         │
Teams thread  <──Flow 2── OneDrive  MartiBot/outbox/<id>.json
```

Why it is built like this:

- **It runs on the desk PC** because Bloomberg (`blpapi`) needs the logged-in Terminal.
- **The flows talk to the PC through a OneDrive folder**, not over HTTP. Nothing listens on a
  port, there is no tunnel, and every action used is a *standard* Power Automate connector
  (Teams, OneDrive for Business), so no Premium licence is needed.
- The cost is latency: Flow 2's OneDrive trigger polls, so a reply shows up a minute or
  three after the agent finishes. The agent itself takes from 30 seconds to a few minutes.

---

## 1. Anthropic API key (once)

The worker calls Claude through the Claude Agent SDK, which needs an API key. Use a key from
the firm's Anthropic Console account (console.anthropic.com → API keys). Set it as a *user*
environment variable, in your own PowerShell window (do not paste the key into chat):

```powershell
[Environment]::SetEnvironmentVariable('ANTHROPIC_API_KEY', '<your key>', 'User')
```

Open a **new** terminal (old ones do not see the variable), then check it works:

```powershell
cd C:\Marti\BGN_LNG; C:\Marti\env_local\Scripts\python.exe -m LNGDesk.teams_bot ask "Which file do you read first for a FOB refresh? One line, no tools."
```

Cost: each question is capped at `max_budget_usd` (8 USD) and `timeout_minutes` (25) in
`LNGDesk/config/teams_bot.yaml`. Every reply ends with the time and cost it took.

## 2. OneDrive folder (once)

The worker already created `MartiBot` in your OneDrive for Business folder
(`OneDrive - BAYEGAN DIS TIC. A.S\MartiBot`, with `inbox`, `outbox`, `answers`, `done`,
`failed`, `processing`). In File Explorer, right-click **MartiBot → Always keep on this
device**, so files Flow 1 creates arrive as real files and not online-only placeholders.

## 3. Teams channel (once)

Create a **standard** channel (Teams flow triggers do not fire in private channels), for
example a team "LNG Desk – Marti" with only you and the trader, channel "Ask Marti". Every
new top-level message in that channel is a question for Marti.

## 4. Flow 1: Teams → OneDrive

make.powerautomate.com → **Create → Automated cloud flow**, name "Marti 1 – question in".

1. **Trigger: Microsoft Teams → When a new channel message is added.** Team and Channel: the
   ones from step 3.
2. **Action: OneDrive for Business → Create file.**
   - Folder Path: `/MartiBot/inbox`
   - File Name: switch to *Expression* (fx) and paste
     ```
     concat(triggerBody()?['id'], '.json')
     ```
   - File Content: *Expression*, paste as one line:
     ```
     string(addProperty(addProperty(addProperty(addProperty(addProperty(addProperty(addProperty(addProperty(json('{}'), 'message_id', triggerBody()?['id']), 'reply_to_id', coalesce(triggerBody()?['replyToId'], '')), 'team_id', coalesce(triggerBody()?['channelIdentity']?['teamId'], '')), 'channel_id', coalesce(triggerBody()?['channelIdentity']?['channelId'], '')), 'from_id', coalesce(triggerBody()?['from']?['user']?['id'], '')), 'from_name', coalesce(triggerBody()?['from']?['user']?['displayName'], '')), 'content', coalesce(triggerBody()?['body']?['content'], '')), 'created', coalesce(triggerBody()?['createdDateTime'], '')))
     ```
     (Built with `addProperty` so quotes and HTML in the message cannot break the JSON.)
3. **Action: Microsoft Teams → Reply with a message in a channel** (the acknowledgement).
   - Post as: **Flow bot**. Post in: **Channel**. Team / Channel: same as the trigger.
   - Message ID: *Expression* `triggerBody()?['id']`
   - Message: `On it – Marti is working on this.`
4. Save.

## 5. Flow 2: OneDrive → Teams

**Create → Automated cloud flow**, name "Marti 2 – answer out".

1. **Trigger: OneDrive for Business → When a file is created (properties only).** Folder:
   `/MartiBot/outbox`. Include subfolders: No.
2. **Action: OneDrive for Business → Get file content.**
   - File: dynamic content **Identifier** from the trigger.
   - Infer Content Type: **No** (this makes the next expression always work).
3. **Action: Data Operation → Compose**, rename it to `Reply`. Inputs, *Expression*:
   ```
   json(base64ToString(body('Get_file_content')?['$content']))
   ```
4. **Action: Microsoft Teams → Reply with a message in a channel.**
   - Post as: **Flow bot**. Post in: **Channel**. Team / Channel: the ones from step 3.
   - Message ID: *Expression* `outputs('Reply')?['message_id']`
   - Message: *Expression* `outputs('Reply')?['html']`
5. Save.

If you renamed an action differently, change `Get_file_content` / `Reply` in the expressions
to match (spaces become underscores).

## 6. Start the worker and let yourself in

1. Double-click `LNGDesk\teams_bot\run_marti_bot.cmd` (or run
   `python -m LNGDesk.teams_bot run` from the repo). Leave the window open.
2. Post anything in the channel. You get "On it", then a refusal quoting your Teams id: the
   allow-list starts empty on purpose.
3. Paste that id under `allowed_users` in `LNGDesk/config/teams_bot.yaml` (with your name and
   the date as a comment). Do the same for the trader after their first post. Restart the worker.
4. Ask a real question.

`python -m LNGDesk.teams_bot status` shows the folders, the allow-list, whether the API key is
set and whether the worker is alive.

**Start it at logon (optional).** Task Scheduler → Create Task → trigger *At log on* of your
user → action *Start a program* `C:\Marti\BGN_LNG\LNGDesk\teams_bot\run_marti_bot.cmd`. It only
works while you are logged in, which Bloomberg needs anyway.

---

## Using it

- **One question per top-level message.** Marti answers in that message's thread.
- **Follow-ups go in a new top-level message, not as a thread reply.** The Teams trigger only
  sees top-level messages. Marti still remembers the conversation: each person has one running
  conversation that carries on until it has been idle for 8 hours (`session_idle_hours`).
- **Start over** by beginning a message with `new` (e.g. `new: value a DES Gate cargo for Mar-27`).
- **Marti cannot ask you mid-task.** When something is unclear Marti puts `QUESTIONS FOR THE DESK`
  at the top of the reply with a default for each; answer in your next message.
- **What Marti may do from Teams** (set in `teams_bot.yaml`): read anything in the repo; run
  Python and the desk modules (Bloomberg, Spark, Platts, FOB refresh, port DB); write only
  under `LNGDesk/deals/`, `LNGDesk/output/` and `LNGDesk/questions.md`. Refused from Teams:
  deleting or moving files, git writes, network tools, `pip`, sending mail, and editing any
  other file (Marti puts the change in the reply instead). The deny list is a speed bump, not a
  sandbox: the real control is who can post in the channel and the allow-list.
- **Long answers** are cut to fit Teams; the full text is saved in `MartiBot\answers\`.

## Records

- `LNGDesk/output/teams_bot/audit.jsonl`: every question, reply, cost, duration and every tool
  call (allowed or refused). `worker.log` alongside it.
- Requests stay in `MartiBot\done\` (or `failed\`), replies in `outbox\` for 2 days, then `done\`.
- The Teams messages themselves are under the tenant's normal Teams retention.

## When something goes wrong

| Symptom | Check |
|---|---|
| No "On it" in Teams | Flow 1 run history (make.powerautomate.com → My flows → Marti 1). |
| "On it" but no answer | `status`: is the worker running? Is there a file in `MartiBot\inbox`? If not, OneDrive is not syncing. |
| File in `outbox` but nothing in Teams | Flow 2 run history. Its trigger polls, so give it 3–5 minutes. |
| Reply says "no working Anthropic API key" | Step 1, then restart the worker from a new window. |
| Reply says a Bloomberg pull failed | The Terminal is not logged in on the desk PC. |
| Request stuck in `failed\` | `worker.log`; the file was not valid JSON (Flow 1 expression) or the agent errored. |

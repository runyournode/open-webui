---
sidebar_position: 46
title: "Run Chat Completions (API)"
---

# Run a whole chat turn with one OpenAI request

**`POST /api/v1/runs/chat/completions` takes an OpenAI chat completion request. Open WebUI runs it the way the chat UI does, including tool calls, and returns the finished answer.**

:::note Fork feature
This route lives on the `feat/chat-completions-run` branch of [runyournode/open-webui](https://github.com/runyournode/open-webui/tree/feat/chat-completions-run). It is not part of upstream Open WebUI. This page is written so it can move to the [docs repository](https://github.com/open-webui/docs) (`docs/reference/`) unchanged if the feature is adopted.
:::

## Why

On `POST /api/chat/completions`, Open WebUI runs the native tool loop only when the request names a saved chat. Without one, the client gets the model's first `tool_calls` back and nothing executes them. To get a finished answer, a client has to do what the UI does ([Server-Side Tool Calling, Path A](https://docs.openwebui.com/reference/server-side-tool-calling#path-a-full-agentic-loop)):

1. create the chat;
2. post the message with `chat_id`, `id`, `user_message` and `session_id`;
3. poll until the task is done;
4. read the answer out of the chat.

This route does those four steps inside Open WebUI. The request is a standard OpenAI chat completion and so is the response. The path ends in `/chat/completions`, so any OpenAI client works once its base URL is set to `<owui>/api/v1/runs`.

| | Who runs the tools | Rounds | Built-in tools | Answer |
| :--- | :--- | :--- | :--- | :--- |
| **`/api/v1/runs/chat/completions`** | Open WebUI | Full native loop | Yes | HTTP body, OpenAI shape, streamed or not |
| `/api/chat/completions` + chat + polling (Path A) | Open WebUI | Full native loop | Yes | In the chat, after polling |
| `/api/chat/completions` + `function_calling: legacy` (Path B) | Open WebUI | One, before the answer | No | HTTP body |
| `/api/chat/completions`, plain | Nobody | — | No | Unexecuted `tool_calls` |

## Quick start

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:3000/api/v1/runs", api_key="sk-...")  # an Open WebUI API key

reply = client.chat.completions.create(
    model="my-workspace-model",  # its tools, filters and default features apply, as in the UI
    messages=[{"role": "user", "content": "What does the order tool say about order 4711?"}],
)
print(reply.choices[0].message.content)
```

```bash
curl -s $OWUI_URL/api/v1/runs/chat/completions \
  -H "Authorization: Bearer $OWUI_KEY" -H "Content-Type: application/json" \
  -d '{"model": "my-workspace-model", "stream": true,
       "messages": [{"role": "user", "content": "Search the web for the latest Open WebUI release."}]}'
```

The route sits next to Open WebUI's other run endpoints (`/api/v1/runs`). It takes the same authentication and permissions as `/api/chat/completions`: an API key or JWT, model access, and tool and feature permissions.

## What it does

The rule is: **the route does what the chat UI does when the user sends the same message.** A chat started by a script can be continued in the UI, and a chat started in the UI can be continued by a script, with the same model call either way.

1. **Saves the conversation as a chat, as the UI does.** The chat is kept, like any chat sent from the UI (see `chat_retention`), and shows up in the user's chat list or in the folder asked for.
   - If the request carries earlier turns, they become the chat's history. Open WebUI rebuilds the prompt of a saved chat from its stored history.
   - `system` and `developer` messages are kept as the system prompt.
2. **Applies the model's settings, as the UI does.** `/api/chat/completions` applies a workspace model's base model, system prompt, parameters, always-on filters and skills by itself. The web UI adds the rest to every request, so this route adds it the way automations and channels do. Each one applies only when the request leaves the field out:

   | Model setting | Request field it fills |
   | :--- | :--- |
   | **Tools**, or the admin's default **Tools** (**Admin Settings > Models > Model Defaults**) for a model without its own list | `tool_ids` |
   | **Default Filters** | `filter_ids` |
   | **Default Features**: web search, image and video generation. Each needs the model's capability and the admin switch. | `features` |
   | **Machine** | `machine_id` |

   - **Code interpreter:** a default **Code Interpreter** is not turned on, because it runs in the browser. Send `"features": {"code_interpreter": true}` if your engine runs server-side.
   - **Memory:** follows the user's own setting.
   - **Folder:** a chat in a folder gets the folder's system prompt, knowledge and machine, as in the UI.
   - **Knowledge:** the model's **Knowledge** is searched through the built-in tools, which this route enables.
   - **Checks:** access and permissions are still checked downstream.
3. **Adds what the UI adds from the user's settings and the chat's.** The UI sends these with every message, so the route does too:

   | Setting | What the route sends |
   | :--- | :--- |
   | The user's **System Prompt** (**Settings > General**) | Added after the model's and the folder's prompts, unless the request has a `system` message or the chat has its own |
   | The user's **Advanced Parameters** (**Settings > General**) | In `params`, over the model's own |
   | The chat's own settings (**Chat Controls**), when continuing with `chat_id` | Its system prompt and parameters, over the user's |
   | **Title**, **tags** and **follow-ups** (**Settings > Interface**) | Generated as the UI asks for them: title and tags for a new chat, follow-ups after every reply |
   | Prompt variables (`{{CURRENT_DATE}}`, `{{CURRENT_TIMEZONE}}`, `{{USER_LANGUAGE}}`…) | Computed in the user's time zone; the language comes from the request's `Accept-Language` |

   Parameters win in this order: the request's `params`, then the chat's, then the user's, then the model's. A top-level field such as `temperature` wins over all of them, as on `/api/chat/completions`.
4. **Runs the turn as the UI does.** It goes through the same pipeline: native tool loop, built-in tools, filters, knowledge and MCP servers. The task gets a session of its own, so built-in tools are offered. A tool that needs the browser gets an immediate "disconnected" answer instead of waiting.
5. **Waits for the turn to finish, then answers.** The reply is the text of the assistant's messages in the turn, without tool-call markup, and the model's reasoning. On request, the whole turn (reasoning, tool calls and their results) comes in an extra `output` field.
   - The turn includes the title, tags and follow-ups, so they add to the response time (several seconds each with a slow task model). Send `"background_tasks": {}` to skip them, or pick a fast **Task Model** in the admin **Settings > Tasks**.

## Request

Any standard field is accepted (`model`, `messages`, `stream`, `stream_options`, `temperature`…), plus these Open WebUI fields, which the OpenAI SDKs send through `extra_body`:

| Field | Meaning |
| :--- | :--- |
| `chat_id` | Continue this saved chat. Only the last user message of `messages` is added; the chat already holds the earlier turns. `409` while a reply is still being written in it; as in the UI, a finished reply can be followed up while its title or follow-ups still generate. |
| `chat_title` | The chat's title, for a new chat or to rename one continued with `chat_id`. No title is generated then, even if `background_tasks` asks for one. |
| `folder_id` | Put the new chat in this folder. It must exist and be writable by the user, else `404`. |
| `folder_path` | Put the new chat in the folder at this path among the user's own folders, such as `"API/Reports"`. Names are matched as in the sidebar (case is ignored). Missing folders are created, with no settings of their own, which needs the **Folders** permission. A folder whose name contains `/` can only be named by `folder_id`. With `folder_id` too, both must name the same folder, else `400`. With `chat_id`, the folder must be the chat's own, else `400`: a chat is not moved. |
| `chat_retention` | What happens to the chat afterwards: `keep` (default, as in the UI), `archive` or `delete`. Archiving or deleting needs the same rights as in the UI: your own chat, and the **Delete chats** permission to delete. With `delete`, no title, tags or follow-ups are generated, since nobody will see them. As in the UI, archiving takes the chat out of its folder. |
| `include_output` | `true` adds the whole turn to the response, as `output` items (see [Response](#response)). Off by default. |
| `tool_ids`, `filter_ids`, `features`, `machine_id` | As on `/api/chat/completions`. They override the model's defaults. Send `"tool_ids": []` to run without the model's tools. |
| `skill_ids` | As on `/api/chat/completions`, added to the model's own skills. |
| `files`, `params`, `variables`, `background_tasks` | As on `/api/chat/completions`. `params` and `variables` are added to what the UI sends (see above). `background_tasks` replaces the UI's choice of title, tags and follow-ups; `{}` skips them. |

Images can be sent as `image_url` content parts. They are stored on the user message the way the UI stores attachments.

Not accepted: client-side tools. A request with `tools` or `tool_choice`, a `role: "tool"` message, or an assistant message with `tool_calls` gets `400`. This route runs Open WebUI's tools; to have the client run its own tools, use `/api/chat/completions`. An empty `"tools": []` is passed through and, as on `/api/chat/completions`, turns built-in tools off.

## Response

`stream: false` (the default) returns a `chat.completion`:

```json
{
  "id": "0dd5…",
  "object": "chat.completion",
  "model": "my-workspace-model",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "Order 4711 shipped on…", "reasoning_content": "Let me look the order up…"}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 14868, "completion_tokens": 49, "total_tokens": 14917},
  "output": [
    {"type": "reasoning", "id": "…", "content": [{"type": "output_text", "text": "Let me look the order up…"}], "status": "completed"},
    {"type": "function_call", "id": "call_1", "call_id": "call_1", "name": "get_order", "arguments": "{\"id\": 4711}", "status": "completed"},
    {"type": "function_call_output", "id": "…", "call_id": "call_1", "output": [{"type": "input_text", "text": "{\"status\": \"shipped\"…}"}], "status": "completed"},
    {"type": "message", "id": "…", "role": "assistant", "content": [{"type": "output_text", "text": "Order 4711 shipped on…"}], "status": "completed"}
  ],
  "chat_id": "92b8…",
  "message_id": "0dd5…"
}
```

- `content` is the text of the assistant's messages in the turn.
- `reasoning_content` holds the model's reasoning across the turn, including the reasoning between tool calls. It is the field Open WebUI uses when it emits the OpenAI format, and the one DeepSeek, vLLM and llama.cpp use. It is left out when the model gave no reasoning.
- `usage` adds up every model call of the turn, so tool rounds are included. When the provider reports them, `prompt_tokens_details.cached_tokens` (prompt cache hits) and `completion_tokens_details.reasoning_tokens` come through too. As in the UI, Open WebUI asks the provider for token counts only when the model has the **Usage** capability; some providers, such as OpenRouter, send them anyway. Without either, `usage` is left out.
- `output`, only with `"include_output": true`, is the whole turn, in order: reasoning, each tool call, its result, and the messages. The items use the [Responses API](https://platform.openai.com/docs/api-reference/responses/object) item format (`reasoning`, `function_call`, `function_call_output`, `message`), which is how Open WebUI saves a reply. A client can use it to show the steps or act on a tool's result.
  - Chat Completions has no field for tool calls the server already ran: `message.tool_calls` asks the client to run them, so they are not put there.
  - Images a tool returned are `input_image` parts whose `image_url` is an Open WebUI file URL (`/api/v1/files/{id}/content`), readable with the same credentials.
  - Calls Open WebUI hides in the chat, and item types other than these four (such as the code interpreter's), are left out.
- `chat_id` and `message_id` point at the saved chat and reply. Clients that don't know these fields ignore them.

`stream: true` returns Server-Sent Events:

- **Chunks:** `chat.completion.chunk` objects carry the text as it is generated, with the reasoning in `delta.reasoning_content` and the answer in `delta.content`. The live reply is read about every 200 ms.
- **Tool calls:** with `"include_output": true`, each tool call and each result is sent once it is complete, as an `output_item` (the same item as in `output`) on a chunk with an empty `delta`. Chunks come in the order of the turn, so a client gets the reasoning, then the call, then its result, and so on. OpenAI clients ignore the field.
- **Keep-alive:** a `: keepalive` comment is sent while tools run.
- **End of stream:** a final chunk with `finish_reason: "stop"`, then a usage chunk if `stream_options.include_usage` is set, then `data: [DONE]`.

If the client disconnects, the turn still finishes and the chat is kept or archived afterwards, as asked. With `delete`, nobody can read the reply any more, so the turn is stopped and the chat deleted.

To follow a turn again after a disconnect, do what the UI does when it reconnects: read `GET /api/v1/chats/{chat_id}` until the reply (`message_id`) is `done`. While it runs, the reply holds the text written so far and the chat's `run_ids` lists the run. This works across instances too: a client can reconnect through any of them.

## Errors

| Status | When |
| :--- | :--- |
| `400` | Malformed request (see above), no `model` or an unknown one, invalid `chat_retention`, `folder_id` and `folder_path` naming different folders, a folder that isn't the continued chat's. |
| `403` / `404` | No access to the model, the chat or the folder; archiving or deleting a chat that isn't yours, deleting without the **Delete chats** permission, creating a folder without the **Folders** permission. |
| `409` | A reply is still being written in `chat_id`, or a tool call needed approval. Nobody can approve a call made through the API, so the call is rejected and the reply closed, as automations do. To run them without asking, send `"params": {"tool_approval_mode": "full"}`, the same choice a user can make in the chat. |
| `502` | The model or the pipeline failed. `detail` holds the error saved on the reply. |

Error bodies carry `chat_id` and `message_id` too. With `stream: true`, an error arrives as a `data: {"error": {...}}` event before `[DONE]`.

## Limits

- **One model per request.** Multi-model side-by-side replies are UI-only.
- **Rewritten text when streaming.** When the live text is rewritten (for example a reasoning tag closing), streaming holds back until the final text is known.
- **The chat runs as the caller.** A `chat_id` shared with write access can be continued, but only the owner can archive or delete it.

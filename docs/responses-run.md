---
sidebar_position: 47
title: "Responses API (runs the whole turn)"
---

# Responses API that runs the whole turn

**`POST /api/v1/responses` accepts an OpenAI Responses API request. Open WebUI runs it the way the chat UI does, with
the model's tools, knowledge, filters and settings, and returns the finished turn as a Responses API response.**

:::note Fork feature
This route lives on the `feat/responses-run` branch of
[runyournode/open-webui](https://github.com/runyournode/open-webui/tree/feat/responses-run). It is not part of upstream
Open WebUI; it is an implementation proposal for
[open-webui#26700](https://github.com/open-webui/open-webui/issues/26700).
:::

## Why

`/openai/responses` forwards the request to the model's provider as it is, so it has none of Open WebUI's features:

- workspace models are refused ("not a valid model ID");
- `tool_ids`, knowledge bases and built-in tools are ignored.

This route works like `/api/chat/completions` sitting next to `/openai/chat/completions`: it runs Open WebUI's own
pipeline. Each request becomes a saved chat turn, run by the same server-side task as a message sent from the UI. Open
WebUI already stores a turn as Responses items (reasoning, tool calls, their results and messages), so the response
is the saved turn.

The work is shared with [the runs chat completions route](./run-chat-completions.md): both start the turn the same way.

## Quick start

```python
from openai import OpenAI

client = OpenAI(base_url='http://localhost:8080/api/v1', api_key='sk-...')  # An Open WebUI API key.

r = client.responses.create(model='my-rag-model', input='What does our travel policy say about trains?')
print(r.output_text)

# Continue the conversation (the same chat in Open WebUI).
r2 = client.responses.create(model='my-rag-model', input='And planes?', previous_response_id=r.id)
```

```bash
curl http://localhost:8080/api/v1/responses \
  -H "Authorization: Bearer $OWUI_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model": "my-rag-model", "input": "What does our travel policy say about trains?"}'
```

## What it does

1. **Defaults.** The UI's defaults apply to the request:
   - the model's own: its tools, default filters, default features and machine;
   - the user's own: their memory setting, system prompt and parameters.
2. **The turn.** The chat is created, or continued, and the turn runs server-side, tool loop included.
3. **The answer.** The response holds the whole turn.

The chat stays in Open WebUI, where it can be read, continued or shared, unless `store` is `false`.

## Request

| Responses field                  | Open WebUI                                                                                   |
|----------------------------------|----------------------------------------------------------------------------------------------|
| `model`                          | Any model the user can use, workspace models included                                        |
| `input`                          | A string, or messages (`input_text`, `output_text`, `input_image` by URL). Earlier messages are saved as the chat's history |
| `instructions`                   | A system message (not carried over to later responses, as in OpenAI)                         |
| `previous_response_id`           | Continue that response's chat, after that response. An older response starts a branch, as editing in the UI does |
| `store`                          | `true` (default) keeps the chat; `false` deletes it once answered                            |
| `background`                     | Answer at once with `status: "in_progress"`. Read the result with `GET /api/v1/responses/{id}` |
| `stream`                         | Responses streaming events (below)                                                           |
| `temperature`, `top_p`, `max_output_tokens`, `reasoning.effort` | Model parameters                                              |
| `text.format`                    | `json_schema` or `json_object`, passed to the model as `response_format`                     |
| `tools`                          | `web_search` / `web_search_preview` and `image_generation` turn on those Open WebUI features. Client `function` tools are refused |
| `metadata`                       | Echoed in the response                                                                       |

Open WebUI fields, in the body (`extra_body` in the OpenAI SDKs), work as in the runs chat completions route:
`tool_ids`, `features`, `filter_ids`, `files`, `params`, `variables`, `folder_id`, `folder_path`, `chat_title`,
`chat_retention` (`keep`, `archive` or `delete`; it wins over `store`), `background_tasks`.

Not supported: `conversation`, `prompt`, client-side function tools and `function_call_output` input items,
`file_id` inputs (pass Open WebUI files in `files`), and `tool_choice` other than `auto`.

## Response

A Responses API `response` object. Its `id` names the chat and the reply (`resp_<chat id>_<message id>`), and
`chat_id` and `message_id` are also given as extra fields. `output` holds the turn in order:

| Item                   | What it is                                                                                    |
|------------------------|-----------------------------------------------------------------------------------------------|
| `reasoning`            | The model's reasoning (`content` of `reasoning_text`), when the model gives it                |
| `mcp_call`             | A tool Open WebUI ran, with `server_label: "open_webui"`, its `arguments`, `output` or `error` |
| `mcp_approval_request` | A tool call waiting for an approval (when reading a response)                                 |
| `message`              | The answer (`output_text` parts)                                                              |

Tools Open WebUI ran are `mcp_call` items, the Responses item for a tool the server ran. They are not
`function_call` items, which ask the client to run the function and send its result back.

`usage` adds up every model call of the turn: `input_tokens` (with `cached_tokens`), `output_tokens` (with
`reasoning_tokens`), `total_tokens`.

### Streaming

`stream: true` sends Responses events as the turn runs:
- `response.created` and `response.in_progress`;
- for each item, `response.output_item.added`, then the text deltas (`response.output_text.delta`, or
  `response.reasoning_text.delta`), then `response.output_item.done`;
- finally `response.completed`, or `response.failed`.

A tool call is sent once its result is in. The SDKs' stream helpers (`client.responses.stream(...)`) work. If the
client leaves, the turn keeps running.

### Other endpoints

| Endpoint                              | What it does                                                                                |
|---------------------------------------|---------------------------------------------------------------------------------------------|
| `GET /api/v1/responses/{id}`          | The response as it stands. While running, its live output (also across instances with Redis) |
| `POST /api/v1/responses/{id}/cancel`  | Stops the turn, as the stop button does, and returns the response (`status: "cancelled"`)     |

To delete a response's chat, use `DELETE /api/v1/chats/{chat_id}`.

**Statuses:** `in_progress`, `completed`, `failed`, `cancelled`, or `incomplete`, with
`incomplete_details.reason`:
- `approval_required`: a tool call waits for an approval, which can be given in the chat;
- `interrupted`: anything else.

## Errors

Errors use OpenAI's shape, `{"error": {"message", "type", "code"}}`, and also keep Open WebUI's `detail`.

| Status | When                                                                                          |
|--------|-----------------------------------------------------------------------------------------------|
| 400    | A request this route can't run                                                                |
| 404    | An unknown or inaccessible model, chat or response                                            |
| 409    | A reply is still running in the chat                                                          |
| 409    | Without `background`: a tool needed an approval nobody could give. The call is closed, as automations close it |
| 502    | The turn ended in an error                                                                    |

## Limits

- **No browser.** Tools that need a browser (client-side code interpreter, browser tools) can't run.
- **No client-side function tools yet.** Mixing them with Open WebUI's tools could come later.
- **Text answers only.** Files or images the turn produced stay in the chat. Their tool calls are in `output`.

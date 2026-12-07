"""Run an OpenAI Responses API request as a chat turn, the way the chat UI runs it.

The request is turned into the runs route's request and started by the same code (utils/chat_run.py): it is saved
as a chat and run by the server-side task the UI uses, so the model's tools, knowledge, filters and settings apply.
Open WebUI already keeps a turn as Responses items, so the reply is the saved turn: reasoning, the tools Open WebUI
ran, and the message.

Tools Open WebUI ran come back as `mcp_call` items, the Responses item for a tool the server ran, rather than as
`function_call` items, which ask the client to run the function. A call still waiting for approval is an
`mcp_approval_request`.

The response id names the chat and the reply: `resp_<chat id>_<message id>`.
"""

import asyncio
import itertools
import json
import time

from fastapi import HTTPException, Request, status
from fastapi.responses import JSONResponse
from open_webui.constants import ERROR_MESSAGES
from open_webui.models.chats import Chats
from open_webui.runs import has_active_runs
from open_webui.utils.chat_run import (
    STREAM_KEEPALIVE_INTERVAL,
    STREAM_POLL_INTERVAL,
    _get_live_output,
    _item_text,
    _Run,
    _validate_request,
    start_run,
)
from open_webui.utils.tool_approval import pending_tool_calls

RESPONSE_ID_PREFIX = 'resp_'
SERVER_LABEL = 'open_webui'

# Responses fields with no Chat Completions counterpart: read here, never passed to the model.
RESPONSES_FIELDS = (
    'input',
    'instructions',
    'previous_response_id',
    'store',
    'background',
    'stream',
    'stream_options',
    'max_output_tokens',
    'reasoning',
    'text',
    'tools',
    'tool_choice',
    'metadata',
    'include',
    'truncation',
    'parallel_tool_calls',
    'max_tool_calls',
    'prompt_cache_key',
    'safety_identifier',
    'service_tier',
    'top_logprobs',
    'user',
)
# Built-in Responses tools that are Open WebUI features.
FEATURE_TOOLS = {'web_search': 'web_search', 'web_search_preview': 'web_search', 'image_generation': 'image_generation'}
# What the response echoes back from the request.
ECHOED_FIELDS = (
    'instructions',
    'metadata',
    'previous_response_id',
    'temperature',
    'top_p',
    'max_output_tokens',
    'reasoning',
    'tool_choice',
    'tools',
    'text',
    'parallel_tool_calls',
)


def _bad_request(detail: str) -> HTTPException:
    return HTTPException(status.HTTP_400_BAD_REQUEST, detail)


# --- Ids ---


def response_id(chat_id: str, message_id: str) -> str:
    return f'{RESPONSE_ID_PREFIX}{chat_id}_{message_id}'


def parse_response_id(value) -> tuple[str, str]:
    """The chat id and message id a response id names (message ids are UUIDs: the last "_" splits them)."""
    if isinstance(value, str) and value.startswith(RESPONSE_ID_PREFIX) and '_' in value[len(RESPONSE_ID_PREFIX) :]:
        chat_id, message_id = value[len(RESPONSE_ID_PREFIX) :].rsplit('_', 1)
        if chat_id and message_id:
            return chat_id, message_id
    raise HTTPException(status.HTTP_404_NOT_FOUND, ERROR_MESSAGES.NOT_FOUND)


# --- Request ---


def _content_parts(content, role: str):
    """Responses message content as Chat Completions content."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise _bad_request('Message content must be a string or a list of parts.')
    parts = []
    for part in content:
        part_type = part.get('type') if isinstance(part, dict) else None
        if part_type in ('input_text', 'output_text', 'text', 'refusal'):
            parts.append({'type': 'text', 'text': part.get('text') or part.get('refusal') or ''})
        elif part_type == 'input_image' and role == 'user':
            url = part.get('image_url')
            if not url:
                raise _bad_request('Images must be given by image_url (file_id is not supported).')
            parts.append({'type': 'image_url', 'image_url': {'url': url, 'detail': part.get('detail') or 'auto'}})
        else:
            raise _bad_request(
                f'Unsupported content part: {part_type}. Pass Open WebUI files in "files".'
                if part_type == 'input_file'
                else f'Unsupported content part: {part_type}.'
            )
    return parts


def input_messages(input_, instructions=None) -> list[dict]:
    """The request's input (and instructions) as Chat Completions messages."""
    messages = [{'role': 'system', 'content': instructions}] if instructions else []
    if isinstance(input_, str):
        return [*messages, {'role': 'user', 'content': input_}]
    if not isinstance(input_, list) or not input_:
        raise _bad_request('input must be a string or a non-empty list of messages.')
    for item in input_:
        if not isinstance(item, dict):
            raise _bad_request('input items must be objects.')
        item_type = item.get('type') or 'message'
        if item_type != 'message':
            if item_type in ('function_call', 'function_call_output', 'mcp_approval_response'):
                raise _bad_request(
                    'Client-side tool calls are not supported here: Open WebUI runs the model tools itself.'
                )
            raise _bad_request(f'Unsupported input item: {item_type}.')
        role = item.get('role')
        if role not in ('user', 'assistant', 'system', 'developer'):
            raise _bad_request(f'Unsupported message role: {role}.')
        messages.append({'role': role, 'content': _content_parts(item.get('content'), role)})
    return messages


def _apply_tools(form_data: dict, tools, tool_choice) -> dict:
    """Built-in Responses tools that Open WebUI has as features; client function tools are refused."""
    if tool_choice not in (None, 'auto'):
        raise _bad_request('Only tool_choice "auto" is supported: the model chooses among its Open WebUI tools.')
    if tools in (None, []):
        return form_data
    if not isinstance(tools, list):
        raise _bad_request('tools must be a list.')
    features = dict(form_data.get('features') or {})
    for tool in tools:
        tool_type = tool.get('type') if isinstance(tool, dict) else None
        if tool_type in FEATURE_TOOLS:
            features[FEATURE_TOOLS[tool_type]] = True
        elif tool_type in ('function', 'custom'):
            raise _bad_request(
                'Client-side function tools are not supported here: Open WebUI runs the model tools itself '
                '(pass tool_ids for other Open WebUI tools).'
            )
        else:
            raise _bad_request(f'Unsupported tool: {tool_type}. Pass Open WebUI tools in tool_ids.')
    return {**form_data, 'features': features}


def _response_format(text) -> dict | None:
    text_format = (text or {}).get('format') if isinstance(text, dict) else None
    if not isinstance(text_format, dict) or text_format.get('type') in (None, 'text'):
        return None
    if text_format['type'] == 'json_object':
        return {'type': 'json_object'}
    if text_format['type'] == 'json_schema':
        return {
            'type': 'json_schema',
            'json_schema': {
                key: text_format[key] for key in ('name', 'schema', 'strict', 'description') if key in text_format
            },
        }
    raise _bad_request(f'Unsupported text format: {text_format["type"]}.')


def _model_fields(form_data: dict) -> dict:
    """Responses model settings under their Chat Completions names."""
    fields = {}
    if form_data.get('max_output_tokens') is not None:
        fields['max_tokens'] = form_data['max_output_tokens']
    reasoning = form_data.get('reasoning')
    if isinstance(reasoning, dict) and reasoning.get('effort'):
        fields['reasoning_effort'] = reasoning['effort']
    response_format = _response_format(form_data.get('text'))
    if response_format:
        fields['response_format'] = response_format
    return fields


def to_chat_request(form_data: dict) -> tuple[dict, str, str, str | None]:
    """The runs route's request for a Responses request, its model, its retention and the message to answer after.

    store false deletes the chat once answered (chat_retention, an Open WebUI field, can say otherwise);
    previous_response_id continues that response's chat, after that response.
    """
    if not isinstance(form_data, dict):
        raise _bad_request('The body must be a JSON object.')
    for unsupported in ('conversation', 'prompt'):
        if form_data.get(unsupported):
            raise _bad_request(f'{unsupported} is not supported: use previous_response_id, input and instructions.')
    chat_form = {key: value for key, value in form_data.items() if key not in RESPONSES_FIELDS}
    chat_form['messages'] = input_messages(form_data.get('input'), form_data.get('instructions'))
    chat_form = _apply_tools(chat_form, form_data.get('tools'), form_data.get('tool_choice'))

    chat_form.update(_model_fields(form_data))

    parent_message_id = None
    if form_data.get('previous_response_id'):
        if form_data.get('chat_id'):
            raise _bad_request('Give previous_response_id or chat_id, not both.')
        chat_form['chat_id'], parent_message_id = parse_response_id(form_data['previous_response_id'])

    if not form_data.get('chat_retention') and form_data.get('store') is False:
        chat_form['chat_retention'] = 'delete'
    model_id, retention = _validate_request(chat_form)
    if form_data.get('background') is True and retention == 'delete':
        raise _bad_request('A background response must be stored: it is read later.')
    return chat_form, model_id, retention, parent_message_id


# --- Response ---


def _parts_text(parts) -> str:
    if isinstance(parts, str):
        return parts
    if not isinstance(parts, list):
        return ''
    return ''.join(str(part.get('text')) for part in parts if isinstance(part, dict) and part.get('text') is not None)


def response_items(output, final: bool = False) -> list[dict]:
    """The turn as Responses output items: reasoning, the tools Open WebUI ran (mcp_call) and messages.

    Calls Open WebUI hides in the chat are left out. A call without its result is in progress while the turn runs;
    once the turn is over (final), it waits for an approval (mcp_approval_request).
    """
    items = [item for item in output if isinstance(item, dict)] if isinstance(output, list) else []
    hidden = {item.get('call_id') for item in items if item.get('type') == 'function_call' and item.get('hidden')}
    results = {item.get('call_id'): item for item in items if item.get('type') == 'function_call_output'}
    response = []
    for index, item in enumerate(items):
        item_type, item_id = item.get('type'), item.get('id') or f'item_{index}'
        if item.get('call_id') is not None and item['call_id'] in hidden:
            continue
        if item_type == 'message':
            content = item.get('content') if isinstance(item.get('content'), list) else []
            response.append(
                {
                    'type': 'message',
                    'id': item_id,
                    'role': 'assistant',
                    'status': item.get('status') or 'completed',
                    'content': [
                        {'type': 'output_text', 'text': str(part['text']), 'annotations': part.get('annotations') or []}
                        for part in content
                        if isinstance(part, dict) and part.get('text') is not None
                    ],
                }
            )
        elif item_type == 'reasoning':
            summary = item.get('summary') if isinstance(item.get('summary'), list) else []
            text = _parts_text(item.get('content'))
            response.append(
                {
                    'type': 'reasoning',
                    'id': item_id,
                    'summary': [
                        {'type': 'summary_text', 'text': str(part['text'])}
                        for part in summary
                        if isinstance(part, dict) and part.get('text') is not None
                    ],
                    **({'content': [{'type': 'reasoning_text', 'text': text}]} if text else {}),
                }
            )
        elif item_type == 'function_call':
            call = {'id': item_id, 'server_label': SERVER_LABEL, 'name': item.get('name') or ''}
            arguments = item.get('arguments') if isinstance(item.get('arguments'), str) else '{}'
            result = results.get(item.get('call_id'))
            if result is None and final and item in pending_tool_calls(items):
                response.append({'type': 'mcp_approval_request', **call, 'arguments': arguments})
                continue
            failed = result is not None and result.get('status') in ('rejected', 'failed', 'incomplete')
            text = _parts_text(result.get('output')) if result is not None else None
            response.append(
                {
                    'type': 'mcp_call',
                    **call,
                    'arguments': arguments,
                    'output': None if failed else text,
                    'error': text if failed else None,
                    'status': ('failed' if failed else 'completed') if result is not None else 'in_progress',
                }
            )
    return response


def responses_usage(message: dict) -> dict | None:
    """The turn's usage, summed over its model calls, in Responses form."""
    usage = message.get('usage')
    if not isinstance(usage, dict):
        return None
    input_tokens = usage.get('input_tokens', usage.get('prompt_tokens'))
    output_tokens = usage.get('output_tokens', usage.get('completion_tokens'))
    if input_tokens is None and output_tokens is None:
        return None
    input_details = usage.get('input_tokens_details') or usage.get('prompt_tokens_details') or {}
    output_details = usage.get('output_tokens_details') or usage.get('completion_tokens_details') or {}
    return {
        'input_tokens': input_tokens or 0,
        'input_tokens_details': {'cached_tokens': input_details.get('cached_tokens') or 0},
        'output_tokens': output_tokens or 0,
        'output_tokens_details': {'reasoning_tokens': output_details.get('reasoning_tokens') or 0},
        'total_tokens': usage.get('total_tokens') or (input_tokens or 0) + (output_tokens or 0),
    }


def build_response(
    *,
    chat_id: str,
    message_id: str,
    model: str,
    created_at: int,
    status_: str,
    output: list | None = None,
    message: dict | None = None,
    error: str | None = None,
    error_code: str = 'server_error',
    incomplete_reason: str | None = None,
    request: dict | None = None,
    background: bool = False,
    store: bool = True,
) -> dict:
    """A Responses API response object, with the chat and message ids as extra fields."""
    request = request or {}
    return {
        'id': response_id(chat_id, message_id),
        'object': 'response',
        'created_at': created_at,
        'status': status_,
        'background': background,
        'error': {'code': error_code, 'message': error} if error else None,
        'incomplete_details': {'reason': incomplete_reason} if incomplete_reason else None,
        'model': model,
        'output': output if output is not None else [],
        'usage': responses_usage(message) if message else None,
        'store': store,
        'tool_choice': 'auto',
        'tools': [],
        'parallel_tool_calls': True,
        'text': {'format': {'type': 'text'}},
        'metadata': {},
        **{key: request[key] for key in ECHOED_FIELDS if request.get(key) is not None},
        'chat_id': chat_id,
        'message_id': message_id,
    }


def openai_error(status_code: int, detail, **extra) -> JSONResponse:
    """An error in OpenAI's shape ({"error": {...}}), keeping Open WebUI's "detail"."""
    message = detail if isinstance(detail, str) else json.dumps(detail)
    error_type = 'invalid_request_error' if 400 <= status_code < 500 else 'server_error'
    return JSONResponse(
        status_code=status_code,
        content={'error': {'message': message, 'type': error_type, 'code': None}, 'detail': detail, **extra},
    )


# --- Running ---


class _Responder:
    """One Responses request: its run and what its response echoes."""

    def __init__(self, run: _Run, form_data: dict, retention: str):
        self.run, self.form_data = run, form_data
        self.created_at = int(time.time())
        self.background = form_data.get('background') is True
        self.store = retention != 'delete'

    @property
    def ids(self) -> dict:
        return {'id': response_id(self.run.chat_id, self.run.message_id), **self.run.ids}

    def response(self, status_: str, **kwargs) -> dict:
        return build_response(
            chat_id=self.run.chat_id,
            message_id=self.run.message_id,
            model=self.run.model_id,
            created_at=self.created_at,
            status_=status_,
            request=self.form_data,
            background=self.background,
            store=self.store,
            **kwargs,
        )

    def completed(self, message: dict) -> dict:
        return self.response('completed', output=response_items(message.get('output'), final=True), message=message)


async def run_response(request: Request, form_data: dict, user):
    """Answer a Responses API request: at once with background, else once the turn is done (or streamed)."""
    chat_form, model_id, retention, parent_message_id = to_chat_request(form_data)
    run = await start_run(request, chat_form, user, model_id, retention, parent_message_id=parent_message_id)
    responder = _Responder(run, form_data, retention)

    if form_data.get('stream') is True:
        from fastapi.responses import StreamingResponse

        return StreamingResponse(_stream(responder), media_type='text/event-stream')
    if responder.background:
        # The run goes on by itself; GET /responses/{id} reads it. The chat is archived after it, if asked.
        asyncio.create_task(run.finish_after_disconnect())
        return responder.response('in_progress')

    try:
        await run.wait()
    except asyncio.CancelledError:
        asyncio.create_task(run.finish_after_disconnect())
        raise
    message, error, error_status = await run.finish()
    if error:
        return openai_error(error_status, error, **responder.ids)
    return responder.completed(message)


class _StreamedItems:
    """What a stream has sent of the response's output items, in order."""

    TEXT_EVENTS = {'message': 'response.output_text', 'reasoning': 'response.reasoning_text'}

    def __init__(self):
        self.sent = []  # one {'id', 'text', 'done'} per output index

    @staticmethod
    def _text(item: dict) -> str:
        return _item_text(item) if item['type'] == 'message' else _parts_text(item.get('content'))

    @staticmethod
    def _shell(item: dict) -> dict:
        if item['type'] == 'message':
            return {**item, 'status': 'in_progress', 'content': []}
        if item['type'] == 'reasoning':
            return {'type': 'reasoning', 'id': item['id'], 'summary': []}
        return item

    def _add(self, item: dict, index: int, events: list) -> dict:
        state = {'id': item['id'], 'text': '', 'done': False}
        self.sent.append(state)
        events.append(('response.output_item.added', {'output_index': index, 'item': self._shell(item)}))
        if item['type'] == 'message':
            part = {'type': 'output_text', 'text': '', 'annotations': []}
            where = {'item_id': item['id'], 'output_index': index, 'content_index': 0}
            events.append(('response.content_part.added', {**where, 'part': part}))
        return state

    def _done(self, item: dict, index: int, text: str, state: dict, events: list):
        where = {'item_id': item['id'], 'output_index': index, 'content_index': 0}
        events.append((f'{self.TEXT_EVENTS[item["type"]]}.done', {**where, 'text': text}))
        if item['type'] == 'message':
            part = {'type': 'output_text', 'text': text, 'annotations': []}
            events.append(('response.content_part.done', {**where, 'part': part}))
        events.append(('response.output_item.done', {'output_index': index, 'item': item}))
        state['done'] = True

    def events(self, output, final: bool = False) -> list[tuple[str, dict]]:
        """The events for what is new: items added, text deltas, items done. An item that isn't ready (a tool still
        running, text that was rewritten) holds back the ones after it, until the turn is over."""
        events = []
        items = response_items(output, final=final)
        for index, item in enumerate(items):
            last = index == len(items) - 1
            if index < len(self.sent):
                state = self.sent[index]
                if state['done']:
                    continue
            elif item['type'] == 'mcp_call' and item['status'] == 'in_progress' and not final:
                break
            else:
                state = self._add(item, index, events)

            prefix = self.TEXT_EVENTS.get(item['type'])
            if prefix is None:
                events.append(('response.output_item.done', {'output_index': index, 'item': item}))
                state['done'] = True
                continue
            text = self._text(item)
            where = {'item_id': item['id'], 'output_index': index, 'content_index': 0}
            if text.startswith(state['text']):
                if len(text) > len(state['text']):
                    events.append((f'{prefix}.delta', {**where, 'delta': text[len(state['text']) :]}))
                    state['text'] = text
            elif last and not final:
                break  # Rewritten while running (e.g. a reasoning tag closing): wait for it to settle.
            if final or not last:
                self._done(item, index, text, state, events)
        return events


async def _stream(responder: _Responder):
    run, sequence = responder.run, itertools.count()
    finished = False

    def sse(event_type: str, data: dict) -> str:
        payload = {'type': event_type, 'sequence_number': next(sequence), **data}
        return f'event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n'

    try:
        yield sse('response.created', {'response': responder.response('in_progress')})
        yield sse('response.in_progress', {'response': responder.response('in_progress')})
        sent = _StreamedItems()
        last_write = time.monotonic()
        while run.running():
            await run.wait(STREAM_POLL_INTERVAL)
            events = sent.events(await _get_live_output(run.request, run.chat_id, run.message_id))
            for event_type, data in events:
                yield sse(event_type, data)
            if events:
                last_write = time.monotonic()
            elif time.monotonic() - last_write > STREAM_KEEPALIVE_INTERVAL:
                yield ': keepalive\n\n'
                last_write = time.monotonic()

        message, error, _ = await run.finish()
        finished = True
        for event_type, data in sent.events(message.get('output'), final=True):
            yield sse(event_type, data)
        if error:
            failed = responder.response(
                'failed', output=response_items(message.get('output'), final=True), message=message, error=error
            )
            yield sse('response.failed', {'response': failed})
        else:
            yield sse('response.completed', {'response': responder.completed(message)})
    finally:
        if not finished:
            asyncio.create_task(run.finish_after_disconnect())


# --- Reading and cancelling ---


async def _saved_reply(response_id_: str, user, permission: str = 'read'):
    chat_id, message_id = parse_response_id(response_id_)
    chat = await Chats.get_accessible_chat_by_id(chat_id, user, permission=permission)
    message = await Chats.get_message_by_id_and_message_id(chat_id, message_id) if chat else None
    if not message or message.get('role') != 'assistant':
        raise HTTPException(status.HTTP_404_NOT_FOUND, ERROR_MESSAGES.NOT_FOUND)
    return chat_id, message_id, message


async def get_response(request: Request, response_id_: str, user, cancelled: bool = False) -> dict:
    """A response as it stands: the saved reply, or the live one while its turn runs."""
    chat_id, message_id, message = await _saved_reply(response_id_, user)
    running = not message.get('done') and await has_active_runs(request.app.state.redis, chat_id)
    output = message.get('output')
    if running:
        output = await _get_live_output(request, chat_id, message_id) or output
    error = message.get('error')
    if isinstance(error, dict):
        error = error.get('content') or error.get('message') or json.dumps(error)

    incomplete_reason = None
    if running:
        status_ = 'in_progress'
    elif cancelled:
        status_ = 'cancelled'
    elif error:
        status_ = 'failed'
    elif message.get('done'):
        status_ = 'completed'
    else:
        status_ = 'incomplete'
        incomplete_reason = 'approval_required' if pending_tool_calls(output or []) else 'interrupted'
    return build_response(
        chat_id=chat_id,
        message_id=message_id,
        model=message.get('model') or '',
        created_at=int(message.get('timestamp') or time.time()),
        status_=status_,
        output=response_items(output, final=not running),
        message=message,
        error=str(error) if error and status_ == 'failed' else None,
        incomplete_reason=incomplete_reason,
    )


async def cancel_response(request: Request, response_id_: str, user) -> dict:
    """Stop a response's turn (as the stop button does), then return it."""
    chat_id, _, message = await _saved_reply(response_id_, user, permission='write')
    running = not message.get('done') and await has_active_runs(request.app.state.redis, chat_id)
    if running:
        from open_webui.main import cancel_runs_by_chat_id_endpoint

        await cancel_runs_by_chat_id_endpoint(request, chat_id, user=user)
        for _ in range(50):  # The run saves the reply as it stops.
            if not await has_active_runs(request.app.state.redis, chat_id):
                break
            await asyncio.sleep(0.1)
    return await get_response(request, response_id_, user, cancelled=running)

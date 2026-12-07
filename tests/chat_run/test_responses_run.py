"""How the Responses route turns a Responses request into a runs request, and a saved turn into a response."""

import os
import tempfile

import pytest
from fastapi import HTTPException

# Importing the backend opens its database: keep it out of the source tree.
os.environ.setdefault('DATA_DIR', tempfile.mkdtemp(prefix='owui-chat-run-'))
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-only-secret')

from open_webui.utils.responses_run import (  # noqa: E402
    _StreamedItems,
    build_response,
    input_messages,
    parse_response_id,
    response_id,
    response_items,
    responses_usage,
    to_chat_request,
)

CHAT, MESSAGE = '2f1c6f4e-0000-4000-8000-000000000001', '9a3b1d2c-0000-4000-8000-000000000002'


def test_response_id_round_trip():
    assert parse_response_id(response_id(CHAT, MESSAGE)) == (CHAT, MESSAGE)
    for bad in ('resp_', 'resp_abc', 'msg_x_y', None, 3):
        with pytest.raises(HTTPException) as e:
            parse_response_id(bad)
        assert e.value.status_code == 404


def test_input_and_instructions_become_messages():
    assert input_messages('Hi', 'Be brief.') == [
        {'role': 'system', 'content': 'Be brief.'},
        {'role': 'user', 'content': 'Hi'},
    ]
    messages = input_messages(
        [
            {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'Look'}]},
            {'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'At what?'}]},
            {'role': 'user', 'content': [{'type': 'input_image', 'image_url': 'data:image/png;base64,AAA'}]},
        ]
    )
    assert messages[0] == {'role': 'user', 'content': [{'type': 'text', 'text': 'Look'}]}
    assert messages[1]['content'] == [{'type': 'text', 'text': 'At what?'}]
    assert messages[2]['content'][0] == {
        'type': 'image_url',
        'image_url': {'url': 'data:image/png;base64,AAA', 'detail': 'auto'},
    }


@pytest.mark.parametrize(
    'input_',
    [
        [],
        [{'type': 'function_call_output', 'call_id': 'c', 'output': 'x'}],
        [{'type': 'item_reference', 'id': 'x'}],
        [{'role': 'tool', 'content': 'x'}],
        [{'role': 'user', 'content': [{'type': 'input_file', 'file_id': 'f'}]}],
        [{'role': 'user', 'content': [{'type': 'input_image', 'file_id': 'f'}]}],
    ],
)
def test_input_refused(input_):
    with pytest.raises(HTTPException) as e:
        input_messages(input_)
    assert e.value.status_code == 400


def test_to_chat_request_maps_responses_fields():
    form, model, retention, parent = to_chat_request(
        {
            'model': 'helper',
            'input': 'Hi',
            'instructions': 'Be brief.',
            'previous_response_id': response_id(CHAT, MESSAGE),
            'max_output_tokens': 300,
            'reasoning': {'effort': 'low', 'summary': 'auto'},
            'text': {'format': {'type': 'json_schema', 'name': 'a', 'schema': {'type': 'object'}, 'strict': True}},
            'tools': [{'type': 'web_search_preview'}],
            'metadata': {'run': '1'},
            'include': ['reasoning.encrypted_content'],
            'temperature': 0.2,
            'tool_ids': ['lookup'],
        }
    )
    assert (model, retention, parent) == ('helper', 'keep', MESSAGE)
    assert form['chat_id'] == CHAT
    assert form['messages'][0] == {'role': 'system', 'content': 'Be brief.'}
    assert form['max_tokens'] == 300 and form['reasoning_effort'] == 'low' and form['temperature'] == 0.2
    assert form['response_format'] == {
        'type': 'json_schema',
        'json_schema': {'name': 'a', 'schema': {'type': 'object'}, 'strict': True},
    }
    assert form['features'] == {'web_search': True} and form['tool_ids'] == ['lookup']
    # Responses-only fields never reach the model.
    for key in ('input', 'instructions', 'metadata', 'include', 'tools', 'text', 'reasoning', 'max_output_tokens'):
        assert key not in form


def test_store_false_deletes_unless_told_otherwise():
    assert to_chat_request({'model': 'm', 'input': 'Hi', 'store': False})[2] == 'delete'
    assert to_chat_request({'model': 'm', 'input': 'Hi', 'store': False, 'chat_retention': 'archive'})[2] == 'archive'
    assert to_chat_request({'model': 'm', 'input': 'Hi'})[2] == 'keep'


@pytest.mark.parametrize(
    'body',
    [
        {'model': 'm', 'input': 'Hi', 'tools': [{'type': 'function', 'name': 'x'}]},
        {'model': 'm', 'input': 'Hi', 'tools': [{'type': 'mcp', 'server_label': 'x'}]},
        {'model': 'm', 'input': 'Hi', 'tool_choice': 'required'},
        {'model': 'm', 'input': 'Hi', 'background': True, 'store': False},
        {'model': 'm', 'input': 'Hi', 'conversation': 'conv_1'},
        {'model': 'm', 'input': 'Hi', 'previous_response_id': response_id(CHAT, MESSAGE), 'chat_id': CHAT},
        {'model': 'm', 'input': 'Hi', 'text': {'format': {'type': 'grammar'}}},
        {'input': 'Hi'},
    ],
)
def test_to_chat_request_refuses(body):
    with pytest.raises(HTTPException) as e:
        to_chat_request(body)
    assert e.value.status_code == 400


OUTPUT = [
    {'type': 'reasoning', 'id': 'r1', 'content': [{'type': 'reasoning_text', 'text': 'Look it up.'}], 'summary': []},
    {'type': 'function_call', 'id': 'fc1', 'call_id': 'c1', 'name': 'lookup', 'arguments': '{"word":"a"}'},
    {'type': 'function_call_output', 'id': 'fo1', 'call_id': 'c1', 'output': [{'type': 'input_text', 'text': 'A-1'}]},
    {'type': 'function_call', 'id': 'h', 'call_id': 'h', 'name': 'x', 'arguments': '{}', 'hidden': True},
    {'type': 'function_call_output', 'id': 'ho', 'call_id': 'h', 'output': []},
    {'type': 'message', 'id': 'm1', 'status': 'completed', 'content': [{'type': 'output_text', 'text': 'It is A-1.'}]},
]


def test_response_items_show_server_tools_as_mcp_calls():
    items = response_items(OUTPUT, final=True)
    assert [i['type'] for i in items] == ['reasoning', 'mcp_call', 'message']
    assert items[0]['content'] == [{'type': 'reasoning_text', 'text': 'Look it up.'}]
    assert items[1] == {
        'type': 'mcp_call',
        'id': 'fc1',
        'server_label': 'open_webui',
        'name': 'lookup',
        'arguments': '{"word":"a"}',
        'output': 'A-1',
        'error': None,
        'status': 'completed',
    }
    assert items[2]['content'] == [{'type': 'output_text', 'text': 'It is A-1.', 'annotations': []}]


def test_response_items_calls_without_results():
    pending = [
        {'type': 'function_call', 'id': 'f', 'call_id': 'c', 'name': 'lookup', 'arguments': '{}', 'status': 'pending'}
    ]
    assert response_items(pending)[0]['status'] == 'in_progress'  # The turn still runs.
    assert response_items(pending, final=True)[0]['type'] == 'mcp_approval_request'
    rejected = [
        *pending,
        {'type': 'function_call_output', 'call_id': 'c', 'status': 'rejected', 'output': [{'text': 'Not run.'}]},
    ]
    item = response_items(rejected, final=True)[0]
    assert (item['status'], item['error'], item['output']) == ('failed', 'Not run.', None)


def test_usage_in_responses_form():
    usage = responses_usage(
        {
            'usage': {
                'input_tokens': 100,
                'output_tokens': 20,
                'prompt_tokens': 40,
                'prompt_tokens_details': {'cached_tokens': 64},
                'completion_tokens_details': {'reasoning_tokens': 5},
            }
        }
    )
    assert usage == {
        'input_tokens': 100,
        'input_tokens_details': {'cached_tokens': 64},
        'output_tokens': 20,
        'output_tokens_details': {'reasoning_tokens': 5},
        'total_tokens': 120,
    }
    assert responses_usage({}) is None


def test_build_response_echoes_the_request():
    response = build_response(
        chat_id=CHAT,
        message_id=MESSAGE,
        model='helper',
        created_at=1,
        status_='completed',
        output=[],
        request={'instructions': 'Be brief.', 'metadata': {'a': '1'}, 'input': 'Hi'},
    )
    assert response['id'] == response_id(CHAT, MESSAGE) and response['object'] == 'response'
    assert response['instructions'] == 'Be brief.' and response['metadata'] == {'a': '1'}
    assert 'input' not in response and response['error'] is None
    assert (response['chat_id'], response['message_id']) == (CHAT, MESSAGE)


def test_stream_events_follow_the_live_output():
    sent = _StreamedItems()
    live = [
        {'type': 'reasoning', 'id': 'r1', 'content': [{'type': 'reasoning_text', 'text': 'Look'}]},
    ]
    events = sent.events(live)
    assert [e[0] for e in events] == ['response.output_item.added', 'response.reasoning_text.delta']

    # The tool runs: the reasoning is done, the call waits for its result before being sent.
    live = [
        {'type': 'reasoning', 'id': 'r1', 'content': [{'type': 'reasoning_text', 'text': 'Look it up.'}]},
        {'type': 'function_call', 'id': 'fc1', 'call_id': 'c1', 'name': 'lookup', 'arguments': '{}'},
    ]
    events = sent.events(live)
    assert [e[0] for e in events] == [
        'response.reasoning_text.delta',
        'response.reasoning_text.done',
        'response.output_item.done',
    ]
    assert events[0][1]['delta'] == ' it up.'

    events = sent.events(OUTPUT, final=True)
    assert [e[0] for e in events] == [
        'response.output_item.added',
        'response.output_item.done',
        'response.output_item.added',
        'response.content_part.added',
        'response.output_text.delta',
        'response.output_text.done',
        'response.content_part.done',
        'response.output_item.done',
    ]
    assert events[1][1]['item']['type'] == 'mcp_call' and events[1][1]['output_index'] == 1
    assert events[4][1]['delta'] == 'It is A-1.'
    assert sent.events(OUTPUT, final=True) == []  # Nothing is sent twice.

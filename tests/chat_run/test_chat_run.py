"""How the run route turns an OpenAI request into a saved chat history, and a saved reply into an answer."""

import os
import tempfile

import pytest
from fastapi import HTTPException

# Importing the backend opens its database: keep it out of the source tree.
os.environ.setdefault('DATA_DIR', tempfile.mkdtemp(prefix='owui-chat-run-'))
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-only-secret')

from open_webui.utils.chat_run import (  # noqa: E402
    apply_model_defaults,
    build_chat_messages,
    get_openai_usage,
    get_reply_text,
)


class User:
    id = 'user-1'
    name = 'Ada'


def test_single_user_message():
    system, history = build_chat_messages([{'role': 'user', 'content': 'Hi'}], 'model-a', User())

    assert system == []
    assert len(history) == 1
    message = history[0]
    assert message['role'] == 'user'
    assert message['content'] == 'Hi'
    assert message['parentId'] is None
    assert message['models'] == ['model-a']
    assert message['user_id'] == 'user-1'


def test_conversation_becomes_a_linked_chain():
    system, history = build_chat_messages(
        [
            {'role': 'system', 'content': 'Be brief.'},
            {'role': 'user', 'content': 'One'},
            {'role': 'assistant', 'content': 'Two'},
            {'role': 'developer', 'content': 'Also polite.'},
            {'role': 'user', 'content': 'Three'},
        ],
        'model-a',
    )

    assert system == [{'role': 'system', 'content': 'Be brief.'}, {'role': 'system', 'content': 'Also polite.'}]
    assert [m['role'] for m in history] == ['user', 'assistant', 'user']
    for parent, child in zip(history, history[1:]):
        assert child['parentId'] == parent['id']
        assert parent['childrenIds'] == [child['id']]
    assert history[1]['done'] is True
    assert history[1]['model'] == 'model-a'


def test_content_parts_split_into_text_and_image_files():
    _, history = build_chat_messages(
        [
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': 'What is'},
                    {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}},
                    {'type': 'text', 'text': 'this?'},
                ],
            }
        ],
        'model-a',
    )

    assert history[0]['content'] == 'What is\nthis?'
    assert history[0]['files'] == [{'type': 'image', 'url': 'data:image/png;base64,AAAA'}]


@pytest.mark.parametrize(
    'messages',
    [
        [],
        None,
        [{'role': 'system', 'content': 'Only a system prompt'}],
        [{'role': 'user', 'content': 'Hi'}, {'role': 'assistant', 'content': 'Hello'}],
        [{'role': 'user', 'content': 'Hi'}, {'role': 'tool', 'content': '42', 'tool_call_id': 'c1'}],
        [
            {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c1'}]},
            {'role': 'user', 'content': 'Hi'},
        ],
        [{'role': 'user', 'content': [{'type': 'input_audio', 'input_audio': {}}]}],
        [{'role': 'assistant', 'content': [{'type': 'image_url', 'image_url': {'url': 'x'}}]}, {'role': 'user'}],
        [{'role': 'narrator', 'content': 'Hi'}],
    ],
)
def test_rejected_requests(messages):
    with pytest.raises(HTTPException) as error:
        build_chat_messages(messages, 'model-a')
    assert error.value.status_code == 400


def test_reply_text_prefers_the_output_items():
    message = {
        'content': '<details type="tool_calls">…</details>Final',
        'output': [
            {'type': 'message', 'content': [{'type': 'output_text', 'text': 'Let me check.'}]},
            {'type': 'function_call', 'name': 'lookup', 'arguments': '{}'},
            {'type': 'function_call_output', 'output': [{'type': 'input_text', 'text': '42'}]},
            {'type': 'message', 'content': [{'type': 'output_text', 'text': 'It is 42.'}]},
        ],
    }
    assert get_reply_text(message) == 'Let me check.\nIt is 42.'
    assert get_reply_text({'content': 'Plain'}) == 'Plain'
    assert get_reply_text({}) == ''


def test_usage_in_openai_terms():
    assert get_openai_usage({'usage': {'input_tokens': 10, 'output_tokens': 5, 'total_tokens': 15}}) == {
        'prompt_tokens': 10,
        'completion_tokens': 5,
        'total_tokens': 15,
    }
    # A tool loop's totals win over the last call's own counts.
    assert get_openai_usage(
        {'usage': {'input_tokens': 20, 'output_tokens': 9, 'prompt_tokens': 12, 'completion_tokens': 4}}
    ) == {'prompt_tokens': 20, 'completion_tokens': 9, 'total_tokens': 29}
    assert get_openai_usage({'usage': {'prompt_tokens': 3, 'completion_tokens': 4}}) == {
        'prompt_tokens': 3,
        'completion_tokens': 4,
        'total_tokens': 7,
    }
    assert get_openai_usage({}) is None
    assert get_openai_usage({'usage': {'duration': 1}}) is None


class App:
    class state:
        MODELS = {
            'helper': {
                'id': 'helper',
                'info': {
                    'meta': {
                        'toolIds': ['markgate_images', 'server:mcp:docs'],
                        'skillIds': ['summarise'],
                        'defaultFilterIds': ['pii'],
                        'defaultFeatureIds': ['web_search', 'code_interpreter'],
                        'machineId': 'machine:dev',
                    }
                },
            },
            'plain': {'id': 'plain'},
        }


class Request:
    app = App


@pytest.mark.asyncio
async def test_model_defaults_fill_what_the_ui_would_send():
    form = await apply_model_defaults(Request(), {'model': 'helper'}, 'helper')

    assert form['tool_ids'] == ['markgate_images', 'server:mcp:docs']
    assert form['filter_ids'] == ['pii']
    assert form['machine_id'] == 'machine:dev'
    # The pipeline adds the model's skills itself; features need the capability and the admin switch.
    assert 'skill_ids' not in form
    assert 'features' not in form


@pytest.mark.asyncio
async def test_client_fields_win_over_model_defaults():
    form = await apply_model_defaults(Request(), {'tool_ids': [], 'machine_id': None}, 'helper')

    assert form['tool_ids'] == []
    assert form['machine_id'] is None
    assert form['filter_ids'] == ['pii']
    assert 'machine_id' not in await apply_model_defaults(Request(), {'terminal_id': 't1'}, 'helper')


@pytest.mark.asyncio
async def test_model_without_settings_adds_nothing():
    assert await apply_model_defaults(Request(), {'model': 'plain'}, 'plain') == {'model': 'plain'}
    assert await apply_model_defaults(Request(), {'model': 'gone'}, 'gone') == {'model': 'gone'}

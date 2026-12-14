import os
from pathlib import Path
import streamlit as st
import torch
from model import Seq2Seq, UNK, tokenize

FALLBACK = '운영시간, 위치, 예약, 예약 취소, 안전교육, 이용료 중 하나를 질문해 주세요.'

@st.cache_resource
def load_model(path, version):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    src, dst = ckpt['src'], ckpt['dst']
    model = Seq2Seq(len(src)+4, len(dst)+4, ckpt['cell'])
    model.load_state_dict(ckpt['weights'])
    return model.eval(), src, ckpt['replies']

st.title('메이커스페이스 FAQ 챗봇')
st.caption('가상 시설 · 교육용 데모 · 이전 대화는 화면에만 표시됩니다.')
path = Path(os.environ.get('CHATBOT_MODEL', str(Path(__file__).with_name('lstm.pt'))))
if not path.is_file():
    st.warning('모델이 없습니다. 먼저 터미널에서 python train.py를 실행하세요.')
    st.stop()
model, src, replies = load_model(str(path), path.stat().st_mtime_ns)
st.caption(f'모델: {path.name} | 예시: 장비 예약 방법 알려줘')
if st.button('대화 초기화'):
    st.session_state.messages = []
messages = st.session_state.setdefault('messages', [])
for role, text in messages:
    st.chat_message(role).write(text)
if question := st.chat_input('질문을 입력하세요', max_chars=160):
    messages.append(('user', question))
    st.chat_message('user').write(question)
    tokens = tokenize(question)
    seq = [src.get(t, UNK) for t in tokens]
    words = [src.get(t, UNK) for t in tokens if t.isalnum()]
    answer = FALLBACK
    if words and sum(i != UNK for i in words) / len(words) >= 0.5:
        generated = model.generate(torch.tensor([seq]))
        if generated is not None:
            answer = replies.get(tuple(generated), FALLBACK)
    messages.append(('assistant', answer))
    st.chat_message('assistant').write(answer)

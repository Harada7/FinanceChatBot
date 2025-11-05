"""
Streamlit front-end para o FinanceChatBot renovado.

Principais mudanças:
- Autenticação com persistência por usuário (cada cliente tem seu próprio arquivo de transações).
- Resumo enxuto, atualizado sempre que uma nova mensagem é processada.
- Visual limpo com foco no chat; métricas e gráfico recolhidos.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import altair as alt
import pandas as pd
import streamlit as st

from llm_service import analyze_with_fallback

# ---------------------------------------------------------------------------
# Configuração inicial
# ---------------------------------------------------------------------------

st.set_page_config(page_title="FinanceChat", layout="wide")

DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

USERS_DB_PATH = DATA_DIR / "users.json"
USERS_DATA_DIR = DATA_DIR / "users_data"
USERS_DATA_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_USERS_DB = {"users": []}
DEFAULT_TRANSACTIONS = {"transacoes": []}

# ---------------------------------------------------------------------------
# Utilidades de IO
# ---------------------------------------------------------------------------


def _read_json(path: Path, default: Dict) -> Dict:
    if not path.exists():
        path.write_text(json.dumps(default, indent=2, ensure_ascii=False), encoding="utf-8")
        return default.copy()
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(obj, dict):
            raise ValueError
        return obj
    except Exception:
        path.write_text(json.dumps(default, indent=2, ensure_ascii=False), encoding="utf-8")
        return default.copy()


def _write_json(path: Path, payload: Dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def load_users_db() -> Dict:
    return _read_json(USERS_DB_PATH, DEFAULT_USERS_DB)


def save_users_db(db: Dict) -> None:
    _write_json(USERS_DB_PATH, db)


def register_user(username: str, password: str) -> None:
    username = username.strip()
    if not username:
        raise ValueError("Informe um usuário.")
    if not password:
        raise ValueError("Informe uma senha.")
    db = load_users_db()
    if any(u.get("username", "").lower() == username.lower() for u in db["users"]):
        raise ValueError("Usuário já cadastrado.")
    db["users"].append({"username": username, "password_hash": _hash_password(password)})
    save_users_db(db)


def verify_user(username: str, password: str) -> bool:
    username = username.strip()
    hashed = _hash_password(password)
    db = load_users_db()
    for entry in db["users"]:
        if entry.get("username", "").lower() == username.lower() and entry.get("password_hash") == hashed:
            return True
    return False


def _sanitize_username(username: str) -> str:
    return "_".join(username.lower().strip().split())


def user_transactions_path(username: str) -> Path:
    safe = _sanitize_username(username)
    return USERS_DATA_DIR / f"{safe}.json"


def load_transactions(username: str) -> Dict:
    return _read_json(user_transactions_path(username), DEFAULT_TRANSACTIONS)


def save_transactions(username: str, payload: Dict) -> None:
    _write_json(user_transactions_path(username), payload)


def load_transactions_df(username: str) -> pd.DataFrame:
    store = load_transactions(username)
    df = pd.DataFrame(store["transacoes"])
    if df.empty:
        return pd.DataFrame(columns=["id", "descricao", "valor", "categoria", "data"])
    df["data"] = pd.to_datetime(df["data"], errors="coerce")
    df["valor"] = pd.to_numeric(df["valor"], errors="coerce").fillna(0.0)
    df["categoria"] = df["categoria"].fillna("Outros").astype(str)
    df = df.dropna(subset=["data"])
    return df.sort_values("data", ascending=True, ignore_index=True)


def refresh_user_state(username: str) -> pd.DataFrame:
    df = load_transactions_df(username)
    st.session_state["transactions_df"] = df
    return df


def format_brl(amount: float) -> str:
    return f"R$ {amount:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _rerun_app() -> None:
    if hasattr(st, "rerun"):
        st.rerun()
    elif hasattr(st, "experimental_rerun"):
        st.experimental_rerun()
    else:
        st.stop()


# ---------------------------------------------------------------------------
# Métricas e agregações
# ---------------------------------------------------------------------------


def sum_period(df: pd.DataFrame, start: str, end: str, category: Optional[str] = None) -> float:
    if df.empty:
        return 0.0
    mask = (df["data"] >= pd.to_datetime(start)) & (df["data"] <= pd.to_datetime(end))
    if category:
        mask &= df["categoria"].str.lower() == category.lower()
    return float(df.loc[mask, "valor"].sum())


def avg_total_last_n_months(df: pd.DataFrame, months: int, category: Optional[str] = None) -> float:
    if df.empty or months <= 0:
        return 0.0
    end = pd.Timestamp.today().normalize()
    start = (end - pd.DateOffset(months=months)).replace(day=1)
    mask = (df["data"] >= start) & (df["data"] <= end)
    if category:
        mask &= df["categoria"].str.lower() == category.lower()
    total = float(df.loc[mask, "valor"].sum())
    return total / months


def month_summary(df: pd.DataFrame, reference: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["categoria", "total"])
    reference = reference or pd.Timestamp.today()
    start = reference.replace(day=1)
    end = reference
    mask = (df["data"] >= start) & (df["data"] <= end)
    agg = df.loc[mask].groupby("categoria", dropna=False)["valor"].sum().reset_index()
    agg.rename(columns={"valor": "total"}, inplace=True)
    return agg.sort_values("total", ascending=False, ignore_index=True)


def dashboard_metrics(df: pd.DataFrame) -> Dict[str, float | int]:
    today = pd.Timestamp.today().normalize()
    month_mask = (df["data"].dt.month == today.month) & (df["data"].dt.year == today.year) if not df.empty else []
    day_total = float(df.loc[df["data"] == today, "valor"].sum()) if not df.empty else 0.0
    month_total = float(df.loc[month_mask, "valor"].sum()) if not df.empty else 0.0
    count_month = int(df.loc[month_mask].shape[0]) if not df.empty else 0
    return {
        "today_total": day_total,
        "month_total": month_total,
        "month_count": count_month,
    }


# ---------------------------------------------------------------------------
# Autenticação
# ---------------------------------------------------------------------------


def ensure_authenticated() -> None:
    if st.session_state.get("authenticated"):
        return

    st.markdown(
        """
        <style>
        body { background: linear-gradient(135deg, #0f172a 0%, #1d3a64 100%); }
        .auth-card {
            max-width: 420px;
            margin: 4rem auto;
            padding: 2.2rem;
            background: rgba(15, 23, 42, 0.85);
            border-radius: 18px;
            box-shadow: 0 25px 60px rgba(8, 15, 30, 0.65);
            color: #f8fafc;
        }
        .auth-card h2 { text-align: center; margin-bottom: 1.2rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.container():
        st.markdown('<div class="auth-card">', unsafe_allow_html=True)
        st.subheader("FinanceChat – Acesse sua conta")
        tab_login, tab_register = st.tabs(["Entrar", "Criar conta"])

        with tab_login:
            with st.form("login_form"):
                user = st.text_input("Usuário", key="login_user").strip()
                password = st.text_input("Senha", type="password", key="login_password")
                submit = st.form_submit_button("Entrar")
            if submit:
                if verify_user(user, password):
                    st.session_state["authenticated"] = True
                    st.session_state["auth_user"] = user
                    st.session_state.pop("messages", None)
                    refresh_user_state(user)
                    st.success("Login realizado com sucesso!")
                    _rerun_app()
                else:
                    st.error("Credenciais inválidas.")

        with tab_register:
            with st.form("register_form"):
                new_user = st.text_input("Usuário", key="register_user").strip()
                new_password = st.text_input("Senha", type="password", key="register_password")
                confirm = st.text_input("Confirmar senha", type="password", key="register_confirm")
                register_submit = st.form_submit_button("Registrar")

            if register_submit:
                if not new_user or not new_password:
                    st.error("Preencha usuário e senha.")
                elif new_password != confirm:
                    st.error("As senhas não conferem.")
                else:
                    try:
                        register_user(new_user, new_password)
                        st.success("Conta criada! Faça login para continuar.")
                    except ValueError as err:
                        st.error(str(err))

        st.markdown("</div>", unsafe_allow_html=True)
    st.stop()


# ---------------------------------------------------------------------------
# Renderização do layout principal
# ---------------------------------------------------------------------------


GLOBAL_STYLE = """
<style>
:root {
  --bg-primary: #0b1220;
  --bg-secondary: #122544;
  --accent: #4cc9f0;
  --accent-strong: #4361ee;
  --text-main: #f8fafc;
  --text-muted: #94a3b8;
  --card-bg: rgba(17, 24, 39, 0.7);
}

.stApp {
  background: radial-gradient(circle at 0% 0%, rgba(67, 97, 238, 0.2), transparent 45%),
              radial-gradient(circle at 100% 20%, rgba(76, 201, 240, 0.18), transparent 55%),
              linear-gradient(160deg, #0b1220 0%, #122544 40%, #0b1220 100%);
  color: var(--text-main);
}

.hero-area {
  margin-top: 1rem;
}

.hero-title {
  font-size: clamp(2rem, 4vw, 2.8rem);
  font-weight: 700;
  color: var(--text-main);
  margin-bottom: 0.4rem;
}

.hero-subtitle {
  font-size: 1rem;
  color: var(--text-muted);
  margin-bottom: 1.5rem;
}

.summary-row {
  display: grid;
  gap: 1rem;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  margin-bottom: 1.6rem;
}

.summary-card {
  background: var(--card-bg);
  border-radius: 16px;
  padding: 1.2rem 1.4rem;
  border: 1px solid rgba(148, 163, 184, 0.16);
  box-shadow: 0 24px 55px rgba(7, 15, 30, 0.45);
}

.summary-card span {
  display: block;
}

.summary-card .label {
  font-size: 0.78rem;
  letter-spacing: 0.08em;
  color: var(--text-muted);
  text-transform: uppercase;
}

.summary-card .value {
  margin-top: 0.5rem;
  font-size: 1.45rem;
  font-weight: 700;
}

.chat-shell {
  background: rgba(12, 20, 36, 0.72);
  border-radius: 22px;
  padding: 1.6rem;
  border: 1px solid rgba(148, 163, 184, 0.12);
  box-shadow: 0 22px 60px rgba(7, 15, 30, 0.55);
}

.bubble {
  padding: 12px 18px;
  border-radius: 16px;
  margin: 10px 0;
  max-width: 85%;
  word-wrap: break-word;
  font-size: 0.98rem;
  line-height: 1.45rem;
}

.bubble.user {
  margin-left: auto;
  background: linear-gradient(135deg, #4cc9f0, #4361ee);
  color: #041126;
  font-weight: 600;
}

.bubble.assistant {
  margin-right: auto;
  background: rgba(248, 250, 252, 0.95);
  color: #0f172a;
}

[data-testid="stChatInput"] textarea {
  background: rgba(12, 20, 36, 0.78);
  color: var(--text-main);
  border-radius: 18px;
  border: 1px solid rgba(148, 163, 184, 0.35);
  padding: 0.85rem 1rem;
}

[data-testid="stChatInput"] button {
  background: linear-gradient(135deg, #4cc9f0, #4361ee);
  border: none;
  color: #041126;
  border-radius: 999px;
  font-weight: 600;
}

[data-testid="stSidebar"] {
  background: rgba(10, 18, 30, 0.92);
  color: var(--text-main);
  border-right: 1px solid rgba(148, 163, 184, 0.18);
}

[data-testid="stSidebar"] .stButton > button {
  background: linear-gradient(135deg, #f87171, #ef4444);
  color: white;
  border: none;
  border-radius: 12px;
}

[data-testid="stSidebar"] .stDownloadButton > button {
  background: linear-gradient(135deg, #4ade80, #10b981);
  color: #041126;
  border: none;
  border-radius: 12px;
  font-weight: 600;
}
</style>
"""


def render_summary(df: pd.DataFrame) -> None:
    metrics = dashboard_metrics(df)
    st.markdown(
        """
        <div class="hero-area">
            <div class="hero-title">Chatbot de Organização Financeira Pessoal</div>
            <div class="hero-subtitle">Converse com o assistente, registre despesas e veja seus totais em tempo real.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="summary-row">', unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="summary-card">
            <span class="label">Hoje</span>
            <span class="value">{format_brl(metrics["today_total"])}</span>
        </div>
        <div class="summary-card">
            <span class="label">Este mês</span>
            <span class="value">{format_brl(metrics["month_total"])}</span>
        </div>
        <div class="summary-card">
            <span class="label">Transações no mês</span>
            <span class="value">{metrics["month_count"]}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("</div>", unsafe_allow_html=True)

    if df.empty:
        return

    month_df = month_summary(df)
    if month_df.empty:
        return

    with st.expander("Distribuição por categoria neste mês"):
        chart = (
            alt.Chart(month_df.rename(columns={"total": "valor"}))
            .mark_arc(innerRadius=60)
            .encode(
                theta=alt.Theta(field="valor", type="quantitative"),
                color=alt.Color(field="categoria", type="nominal"),
                tooltip=[
                    alt.Tooltip(field="categoria", type="nominal", title="Categoria"),
                    alt.Tooltip(field="valor", type="quantitative", title="Total", format=".2f"),
                ],
            )
            .properties(width="container", height=320)
            .configure_view(stroke=None)
            .configure(background="rgba(0,0,0,0)")
        )
        st.altair_chart(chart, use_container_width=True)


def init_messages_for_user(username: str) -> None:
    if st.session_state.get("messages_user") == username and "messages" in st.session_state:
        return
    st.session_state["messages_user"] = username
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Olá! Posso registrar gastos e responder perguntas sobre seus totais por período ou categoria.",
        }
    ]


def add_transaction_for_user(username: str, tx: Dict) -> Dict:
    store = load_transactions(username)
    next_id = (max((t.get("id", 0) for t in store["transacoes"]), default=0)) + 1
    cleaned = {
        "id": next_id,
        "descricao": str(tx.get("descricao", "Transação")).strip(),
        "categoria": str(tx.get("categoria", "Outros")).strip(),
        "valor": float(tx.get("valor", 0.0)),
        "data": _safe_date(tx.get("data")),
    }
    store["transacoes"].append(cleaned)
    save_transactions(username, store)
    refresh_user_state(username)
    return cleaned


def _safe_date(raw: Optional[str]) -> str:
    try:
        dt = datetime.fromisoformat(str(raw))
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return datetime.now().strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Fluxo principal
# ---------------------------------------------------------------------------


ensure_authenticated()
st.markdown(GLOBAL_STYLE, unsafe_allow_html=True)

current_user = st.session_state["auth_user"]

if "transactions_df" not in st.session_state:
    refresh_user_state(current_user)

init_messages_for_user(current_user)

df_cache = st.session_state["transactions_df"]

render_summary(df_cache)

st.markdown('<div class="chat-shell">', unsafe_allow_html=True)
for message in st.session_state["messages"]:
    role = message["role"]
    css_role = "user" if role == "user" else "assistant"
    st.markdown(f'<div class="bubble {css_role}">{message["content"]}</div>', unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

has_chat_input = hasattr(st, "chat_input")
user_text = st.chat_input("Digite sua mensagem...") if has_chat_input else None

if not has_chat_input:
    c1, c2 = st.columns([4, 1])
    with c1:
        fallback_text = st.text_input("Mensagem")
    with c2:
        fallback_send = st.button("Enviar")
    if fallback_send and fallback_text:
        user_text = fallback_text

if user_text:
    st.session_state["messages"].append({"role": "user", "content": user_text})
    try:
        result = analyze_with_fallback(user_text)
    except Exception as err:
        st.error("Erro ao chamar analyze_with_fallback.")
        st.exception(err)
        st.stop()

    intent = result.get("intent")
    df_cache = st.session_state["transactions_df"]

    if intent == "register_transaction":
        tx = result.get("transaction", {})
        saved = add_transaction_for_user(current_user, tx)
        msg = (
            f"**Transação registrada!**<br>"
            f"**Descrição:** {saved['descricao']}<br>"
            f"**Categoria:** {saved['categoria']}<br>"
            f"**Valor:** {format_brl(saved['valor'])}<br>"
            f"**Data:** {saved['data']}"
        )
        st.session_state["messages"].append({"role": "assistant", "content": msg})
    elif intent == "query":
        query = result.get("query", {})
        df_cache = st.session_state["transactions_df"]
        response = "Não encontrei dados para a consulta."

        if query.get("type") in {"sum_total_period", "sum_by_category_period"} and "period" in query:
            start = query["period"]["start"]
            end = query["period"]["end"]
            category = query.get("category")
            total = sum_period(df_cache, start, end, category)
            label = query.get("label") or f"entre {start} e {end}"
            if category:
                response = f"Total em **{category}** {label}: **{format_brl(total)}**"
            else:
                response = f"Total geral {label}: **{format_brl(total)}**"
        elif query.get("type") == "avg_total_last_n_months":
            months = int(query.get("months", 3))
            category = query.get("category")
            avg_value = avg_total_last_n_months(df_cache, months, category)
            label = query.get("label") or f"nos últimos {months} meses"
            if category:
                response = f"Média {label} em **{category}**: **{format_brl(avg_value)}**"
            else:
                response = f"Média mensal total {label}: **{format_brl(avg_value)}**"

        st.session_state["messages"].append({"role": "assistant", "content": response})
    else:
        fallback = result.get("message", "Posso registrar gastos e responder por períodos e categorias.")
        st.session_state["messages"].append({"role": "assistant", "content": fallback})

    # Recalcula DataFrame em cache para a renderização deste ciclo.
    refresh_user_state(current_user)
    df_cache = st.session_state["transactions_df"]

    # Força atualização visual das seções, mantendo a conversa.
    _rerun_app()

st.markdown("---")

with st.sidebar:
    st.subheader("Perfil")
    st.caption(f"Usuário: {current_user}")
    data_path = user_transactions_path(current_user)
    st.download_button(
        "Baixar minhas transações",
        data=data_path.read_bytes() if data_path.exists() else b"{}",
        file_name=f"transacoes_{_sanitize_username(current_user)}.json",
        mime="application/json",
    )
    if st.button("Sair da conta"):
        st.session_state.clear()
        _rerun_app()

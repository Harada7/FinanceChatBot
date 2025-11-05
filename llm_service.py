import os
import re
import json
import unicodedata
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple, Literal
from dateutil import parser as dateparser

# -----------------------------------------
# Prompt de sistema do especialista financeiro (usado quando houver LLM real)
# -----------------------------------------
FINANCE_SYSTEM_PROMPT = """
Você é um Especialista em Finanças Pessoais.
Tarefas:
1) Entender mensagens em português do Brasil sobre gastos/receitas.
2) Quando a mensagem descrever uma transação, EXTRAIA campos estruturados:
   - intent = "register_transaction"
   - transaction = { descricao:str, valor:float (em BRL), categoria:str, data:YYYY-MM-DD }
3) Quando a mensagem for uma pergunta/análise, identifique:
   - intent = "query"
   - query = {
       type: "sum_by_category_period" | "avg_total_last_n_months" | "sum_total_period" | "list_recent",
       category?: str,
       months?: int,
       period?: {"start":"YYYY-MM-DD","end":"YYYY-MM-DD"}
     }
4) Se for conversa leve, retorne:
   - intent = "smalltalk"
Responda SEMPRE um JSON VÁLIDO, em uma ÚNICA linha.
Categorias sugeridas: ["Alimentação","Transporte","Lazer","Moradia","Saúde","Educação","Compras","Renda","Outros"]
"""

# -----------------------------------------
# Integração com OpenAI opcional
#   - Deixe a chave no ambiente: OPENAI_API_KEY
#   - Modelo pode ser configurado por OPENAI_MODEL (ex: "gpt-4o-mini")
# -----------------------------------------
def _call_openai_chat(system_prompt: str, user_text: str) -> Optional[str]:
    api_key = os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    if not api_key:
        return None
    try:
        # Biblioteca openai >= 1.x
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": user_text.strip()},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content
    except Exception:
        # Silenciosamente cai para heurística
        return None

# -----------------------------------------
# Heurísticas locais (fallback) para análise
# -----------------------------------------

PT_CATEGORIES = {
    "alimentação": ["cafe", "lanche", "comida", "restaurante", "pizza", "hamburguer", "mercado", "supermercado", "alimento"],
    "transporte": ["uber", "gasolina", "carro", "onibus", "metro", "metro", "estacionamento", "passagem", "taxi"],
    "lazer": ["cinema", "show", "netflix", "filme", "bar", "balada", "parque", "viagem", "lazer"],
    "moradia": ["aluguel", "condominio", "energia", "agua", "internet", "luz", "iptu"],
    "saúde": ["remedio", "farmacia", "consulta", "dentista", "exame", "academia", "plano de saude"],
    "educação": ["curso", "mensalidade", "livro", "faculdade", "escola", "formacao"],
    "compras": ["roupa", "eletronico", "sapato", "celular", "shopping", "loja"],
    "investimentos": ["investi", "investimento", "acoes", "cdb", "tesouro", "apliquei", "poupanca", "poupança", "bolsa"],
    "renda": ["salario", "freela", "rendimentos", "bonus", "recebi", "ganhei", "entrada"],
    "outros": ["outros"],
}


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _contains_keyword(text: str, keyword: str) -> bool:
    pattern = rf"\b{re.escape(keyword)}\b"
    return re.search(pattern, text) is not None

def _detect_category(text: str) -> str:
    normalized = _normalize(text)
    for category, keywords in PT_CATEGORIES.items():
        for kw in keywords:
            if _contains_keyword(normalized, kw):
                return category.capitalize()
    # se o próprio nome da categoria for citado explicitamente
    for category in PT_CATEGORIES.keys():
        if _contains_keyword(normalized, _normalize(category)):
            return category.capitalize()
    return "Outros"

def _extract_value_brl(text: str) -> Optional[float]:
    """
    Extrai primeiro número que pareça valor em BRL:
    Exemplos aceitos: 15, 15.00, 15,00, R$ 15, R$15, R$15,99, 1.250,45 etc.
    """
    t = text.lower().replace("r$", " ").replace("reais", " ")
    # aceita formatos 1.234,56 ou 1234,56 ou 1234.56
    matches = re.findall(r"(?<!\d)(\d{1,3}(?:\.\d{3})*(?:,\d{2})|\d+(?:[\.,]\d{2})?)(?!\d)", t)
    if not matches:
        return None
    raw = matches[0]
    # normaliza para ponto decimal
    raw = raw.replace(".", "_").replace(",", ".").replace("_", "")
    try:
        return float(raw)
    except ValueError:
        return None

def _extract_date_pt(text: str, now: Optional[datetime] = None) -> str:
    now = now or datetime.now()
    t = text.lower()

    # Palavras-chave comuns
    if "hoje" in t:
        return now.strftime("%Y-%m-%d")
    if "ontem" in t:
        return (now - timedelta(days=1)).strftime("%Y-%m-%d")

    # "mês passado"
    if "mês passado" in t or "mes passado" in t:
        first_this_month = now.replace(day=1)
        last_prev_month = first_this_month - timedelta(days=1)
        return last_prev_month.strftime("%Y-%m-%d")

    # tenta parsear dd/mm/yyyy ou similares
    # usa dateutil parser com dayfirst
    explicit_markers = [
        r"\d{1,2}[/-]\d{1,2}",
        r"\d{4}[/-]\d{1,2}[/-]\d{1,2}",
        r"dia\s+\d{1,2}",
        "janeiro",
        "fevereiro",
        "março",
        "marco",
        "abril",
        "maio",
        "junho",
        "julho",
        "agosto",
        "setembro",
        "outubro",
        "novembro",
        "dezembro",
    ]
    if any((marker in t) or re.search(marker, t) for marker in explicit_markers):
        try:
            dt = dateparser.parse(text, dayfirst=True, fuzzy=True)
            if dt:
                return dt.strftime("%Y-%m-%d")
        except Exception:
            pass

    return now.strftime("%Y-%m-%d")

def _guess_intent(text: str) -> Literal["register_transaction", "query", "smalltalk"]:
    t = _normalize(text.strip())
    # sinais de pergunta/consulta
    if any(
        phrase in t
        for phrase in [
            "quanto gastei",
            "gastos",
            "media",
            "últimos",
            "ultimos",
            "mes",
            "listar",
            "mostra",
            "meu total",
            "total",
            "saldo",
        ]
    ):
        return "query"
    # sinais de transação: verbo + valor
    if _extract_value_brl(t) is not None or any(x in t for x in ["comprei", "paguei", "gastei", "pague", "recebi", "investi", "transferi", "ganhei"]):
        return "register_transaction"
    return "smalltalk"

def _parse_query(text: str) -> Dict:
    t = _normalize(text)
    # Categoria, se citada
    cat = None
    for k in PT_CATEGORIES.keys():
        if k != "outros" and _contains_keyword(t, _normalize(k)):
            cat = k.capitalize()
            break

    # Janela temporal (simples)
    now = datetime.now()
    if "hoje" in t:
        day = now.strftime("%Y-%m-%d")
        qtype = "sum_by_category_period" if cat else "sum_total_period"
        return {"type": qtype, "category": cat, "period": {"start": day, "end": day}, "label": "de hoje"}
    if "ontem" in t:
        yesterday = (now - timedelta(days=1)).strftime("%Y-%m-%d")
        qtype = "sum_by_category_period" if cat else "sum_total_period"
        return {"type": qtype, "category": cat, "period": {"start": yesterday, "end": yesterday}, "label": "de ontem"}

    semana_atual_markers = ["esta semana", "essa semana", "nesta semana", "nessa semana"]
    if any(marker in t for marker in semana_atual_markers):
        start_week = (now - timedelta(days=now.weekday())).strftime("%Y-%m-%d")
        end_week = now.strftime("%Y-%m-%d")
        qtype = "sum_by_category_period" if cat else "sum_total_period"
        return {
            "type": qtype,
            "category": cat,
            "period": {"start": start_week, "end": end_week},
            "label": "desta semana",
        }

    semana_passada_markers = ["semana passada", "ultima semana", "última semana"]
    if any(marker in t for marker in semana_passada_markers):
        end_prev_week = (now - timedelta(days=now.weekday() + 1))
        start_prev_week = end_prev_week - timedelta(days=6)
        qtype = "sum_by_category_period" if cat else "sum_total_period"
        return {
            "type": qtype,
            "category": cat,
            "period": {
                "start": start_prev_week.strftime("%Y-%m-%d"),
                "end": end_prev_week.strftime("%Y-%m-%d"),
            },
            "label": "da semana passada",
        }

    # Este mês
    if any(marker in t for marker in ["este mes", "nesse mes", "esse mes", "neste mes", "no mes atual"]):
        start = now.replace(day=1).strftime("%Y-%m-%d")
        end = now.strftime("%Y-%m-%d")
        qtype = "sum_by_category_period" if cat else "sum_total_period"
        return {"type": qtype, "category": cat, "period": {"start": start, "end": end}, "label": "deste mês"}
    # Mês passado
    if "mês passado" in t or "mes passado" in t:
        first_this = now.replace(day=1)
        last_prev = first_this - timedelta(days=1)
        start_prev = last_prev.replace(day=1).strftime("%Y-%m-%d")
        end_prev = last_prev.strftime("%Y-%m-%d")
        qtype = "sum_by_category_period" if cat else "sum_total_period"
        return {"type": qtype, "category": cat, "period": {"start": start_prev, "end": end_prev}, "label": "do mês passado"}
    # Últimos N meses
    m = re.search(r"ultim[oa]s?\s+(\d+)\s+mes(es)?", t)
    if m:
        n = int([g for g in m.groups() if g][0])
        return {"type": "avg_total_last_n_months", "months": n, "category": cat, "label": f"dos últimos {n} meses"}

    # Fallback: total geral
    return {
        "type": "sum_total_period",
        "category": cat,
        "period": {"start": "1970-01-01", "end": now.strftime("%Y-%m-%d")},
        "label": "desde o início do registro",
    }

def _parse_transaction(text: str) -> Dict:
    valor = _extract_value_brl(text) or 0.0
    categoria = _detect_category(text)
    data = _extract_date_pt(text)
    # descrição: primeiras palavras até 6 tokens
    desc = " ".join(text.strip().split()[:6]) if text.strip() else "Transação"
    return {
        "descricao": desc,
        "valor": float(valor),
        "categoria": categoria,
        "data": data
    }

def analyze_with_fallback(user_text: str) -> Dict:
    """
    1) Tenta LLM (OpenAI) retornar JSON estruturado (intent/transaction/query).
    2) Se falhar ou não houver chave, usa heurística local.
    """
    llm_raw = _call_openai_chat(FINANCE_SYSTEM_PROMPT, user_text)
    if llm_raw:
        # Tenta extrair primeira estrutura JSON
        try:
            # pega o primeiro objeto JSON do texto
            jtxt = re.search(r"\{.*\}", llm_raw, re.S)
            if jtxt:
                data = json.loads(jtxt.group(0))
                # Checagem mínima de campos
                if "intent" in data and data["intent"] in {"register_transaction", "query", "smalltalk"}:
                    return data
        except Exception:
            pass

    # Fallback heurístico
    intent = _guess_intent(user_text)
    if intent == "register_transaction":
        return {"intent": "register_transaction", "transaction": _parse_transaction(user_text)}
    if intent == "query":
        return {"intent": "query", "query": _parse_query(user_text)}
    return {"intent": "smalltalk", "message": "Posso registrar gastos, responder totais por categoria e período, e calcular médias mensais. Como posso ajudar?"}

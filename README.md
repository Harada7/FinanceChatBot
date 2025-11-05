# FinanceChatBot

Aplicação Streamlit que registra e analisa despesas pessoais por meio de uma interface de chat. O usuário conversa com o assistente em português, informa novos lançamentos e solicita consultas sobre médias ou totais em diferentes períodos.

## Principais recursos

- **Autenticação integrada:** cadastro e login com senhas hash em `data/users.json`. Cada usuário mantém seu próprio arquivo de transações em `data/users_data/`.
- **Persistência segura:** dados gravados em JSON; a primeira execução cria automaticamente a estrutura necessária.
- **Atendimento em linguagem natural:** heurísticas locais e integração opcional com OpenAI interpretam valores, datas, categorias e intenções de consulta.
- **Resumo em tempo real:** métricas de hoje e do mês, além de distribuição por categoria (Altair), atualizadas imediatamente após cada interação.
- **Interface enxuta:** layout responsivo com foco no chat, gráfico disponível em um expander e opção de download dos dados do usuário.

## Requisitos

- Python 3.12+
- Bibliotecas listadas em `requirements.txt`
- Opcional: chave `OPENAI_API_KEY` para usar um modelo OpenAI configurado em `OPENAI_MODEL`

Instale as dependências:

```bash
pip install -r requirements.txt
```

## Como executar

1. (Opcional) Defina a chave da OpenAI no ambiente:
   ```bash
   export OPENAI_API_KEY="sua_chave"
   ```
2. Inicie a aplicação:
   ```bash
   streamlit run main_chatbot.py
   ```
3. Crie uma conta na tela inicial ou acesse com um usuário já registrado.
4. Use o chat para registrar gastos, por exemplo:
   - `Comprei um café por R$ 12 hoje`
   - `Investi 500 reais em tesouro direto`
   - `Quanto gastei este mês?`

## Estrutura do projeto

```
FinanceChatBot/
├── main_chatbot.py       # Interface Streamlit e lógica de sessão
├── llm_service.py        # Heurísticas e fallback para interpretação de mensagens
├── requirements.txt      # Dependências do projeto
└── data/
    ├── users.json        # Cadastro de usuários (username + hash da senha)
    └── users_data/       # Arquivos de transações por usuário
```

Os arquivos de dados são criados automaticamente. O padrão `transacoes.json` foi substituído por registros separados por cliente.

## Fluxo de interpretação

1. `main_chatbot.py` envia a mensagem para `analyze_with_fallback`.
2. `llm_service.py` tenta usar um modelo OpenAI (caso configurado). Se falhar, aplica heurísticas locais com normalização e regex para extrair:
   - valor em reais;
   - categoria sugerida;
   - período solicitado (hoje, ontem, semana, mês, últimos N meses);
   - intenção (`register_transaction`, `query`, `smalltalk`).
3. A camada de interface grava a transação no arquivo do usuário ou responde à consulta com base no DataFrame atualizado.

## Dados e privacidade

- Cada usuário possui um JSON exclusivo em `data/users_data/<usuario>.json`.
- As senhas são armazenadas somente como hash SHA-256.
- Para exportar os dados, use o botão “Baixar minhas transações” na barra lateral.

## Desenvolvimento

Sugestões para evoluções futuras:

- Integrar banco relacional ou NoSQL para maior escala.
- Adicionar testes automatizados (pytest) para as heurísticas de análise.
- Incorporar dashboards adicionais (tendência semanal, top categorias).
- Internacionalizar o chat para outros idiomas.

## Licença

Este projeto é fornecido sem licença explícita. Adapte ou distribua conforme necessário, respeitando dependências de terceiros.

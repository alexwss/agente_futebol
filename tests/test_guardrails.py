from unittest.mock import MagicMock
from guardrails import guardrail_topico


def _llm(content: str) -> MagicMock:
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=content)
    return llm


def test_sim_retorna_true():
    assert guardrail_topico("O que é pênalti?", _llm("sim")) is True


def test_nao_retorna_false():
    assert guardrail_topico("Qual a receita de bolo?", _llm("não")) is False


def test_sim_maiusculo_retorna_true():
    assert guardrail_topico("O que é impedimento?", _llm("Sim")) is True


def test_palavra_sem_sim_retorna_false():
    assert guardrail_topico("Algo?", _llm("Assertivo")) is False


def test_llm_chamado_uma_vez():
    llm = _llm("sim")
    guardrail_topico("Regra do lateral?", llm)
    llm.invoke.assert_called_once()


def test_pergunta_incluida_na_mensagem():
    llm = _llm("sim")
    guardrail_topico("Qual a regra do impedimento?", llm)
    mensagens = llm.invoke.call_args[0][0]
    assert any("impedimento" in m.content for m in mensagens)

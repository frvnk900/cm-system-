import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.db.db import get_db
from app.api.db.fetch_state_ import meta_cooldown_until
from app.api.routes.comments import comments
from app.api.schema.classified_comment_model import ClassifiedComment
from app.api.schema.comment_sentiment_model import CommentSentimentRecord
from app.api.schema.fetch_state_model import ServiceState
from app.api.schema.pages_model import Page
from app.services.get_pages_ import MetaAPIError, MetaRateLimitError


@pytest.fixture
def database():
	engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
	for model in (Page, ClassifiedComment, CommentSentimentRecord, ServiceState):
		model.__table__.create(engine)
	session = sessionmaker(bind=engine, autoflush=False, autocommit=False)()
	session.add(Page(id=1, name="Lilongwe", meta_page_id="page_1", access_token="page-token"))
	session.add(ClassifiedComment(comment_id="c1", body_hash="x", page_id="page_1"))
	session.commit()
	yield session
	session.close()


@pytest.fixture
def client(database):
	application = FastAPI()
	application.include_router(comments.router)
	application.dependency_overrides[get_db] = lambda: database
	return TestClient(application)


def _meta(monkeypatch, fail_with=None):
	calls = []

	def fake_delete(comment_id, token):
		calls.append((comment_id, token))
		if fail_with is not None:
			raise fail_with
		return {"success": True}

	monkeypatch.setattr(comments, "delete_comment", fake_delete)
	return calls


def test_page_is_found_from_the_database_and_one_call_is_made(monkeypatch, client):
	calls = _meta(monkeypatch)

	assert client.delete("/comments/c1").status_code == 200
	assert calls == [("c1", "page-token")]


def test_unknown_comment_makes_no_meta_call(monkeypatch, client):
	calls = _meta(monkeypatch)

	assert client.delete("/comments/unknown").status_code == 404
	assert calls == []


def test_already_deleted_comment_is_not_found(monkeypatch, client):
	_meta(monkeypatch, MetaAPIError("Meta Graph API error (400): Object with ID 'c1' does not exist"))

	response = client.delete("/comments/c1")

	assert response.status_code == 404
	assert response.json() == {"detail": "Comment was not found"}


def test_request_limit_pauses_further_deletes(monkeypatch, client, database):
	calls = _meta(monkeypatch, MetaRateLimitError("(#4) Application request limit reached"))

	assert client.delete("/comments/c1").status_code == 429
	assert meta_cooldown_until(database) is not None
	assert client.delete("/comments/c1").status_code == 429
	assert len(calls) == 1

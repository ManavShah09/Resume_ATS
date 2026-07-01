"""
agent_manager.py

Manages Azure AI agent versioning and LLM chat completions.

All database operations use synchronous SQLAlchemy APIs internally
because the Azure AI Projects SDK is inherently synchronous.
When called from async endpoints, wrap with:
    await anyio.to_thread.run_sync(agent_manager.process_with_agent, ...)
"""

import hashlib
import logging
import os

from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import PromptAgentDefinition
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv
from sqlalchemy import select
from sqlalchemy.orm import Session

from database import AgentCache

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()


class AgentManager:
    def __init__(self):
        connection_string = os.environ.get("PROJECT_CONNECTION_STRING")
        self.deployment_name = os.environ.get("MODEL_DEPLOYMENT_NAME")

        if not connection_string:
            logger.warning("Warning: PROJECT_CONNECTION_STRING is not set.")
            self.project_client = None
        else:
            self.project_client = AIProjectClient(
                credential=DefaultAzureCredential(),
                endpoint=connection_string,
            )

    # ------------------------------------------------------------------
    # Private helpers — synchronous (Azure SDK is sync-only)
    # ------------------------------------------------------------------

    def _get_agent(self, db: Session, agent_type: str, instructions: str) -> str:
        """
        Looks up an agent version in the cache (SQLite).
        Creates a new version via Azure AI Projects if instructions changed.
        Accepts a plain synchronous Session (used inside run_in_executor).
        """
        if not self.project_client:
            raise ValueError(
                "Project client is not initialized. "
                "Please set PROJECT_CONNECTION_STRING."
            )

        instruction_hash = hashlib.sha256(instructions.encode("utf-8")).hexdigest()

        cache_entry = db.execute(
            select(AgentCache).filter(AgentCache.agent_type == agent_type)
        ).scalar_one_or_none()

        if cache_entry and cache_entry.instruction_hash == instruction_hash:
            logger.debug("Agent cache hit | agent_type='%s'", agent_type)
            return cache_entry.agent_id

        logger.info(
            "Agent cache miss — creating new version | agent_type='%s'", agent_type
        )
        definition = PromptAgentDefinition(
            model=self.deployment_name,
            instructions=instructions,
        )
        version = self.project_client.agents.create_version(
            agent_name=f"{agent_type}-agent",
            definition=definition,
            description=f"Agent for {agent_type}",
        )

        if cache_entry:
            cache_entry.agent_id = version.id
            cache_entry.instruction_hash = instruction_hash
        else:
            db.add(
                AgentCache(
                    agent_type=agent_type,
                    agent_id=version.id,
                    instruction_hash=instruction_hash,
                )
            )
        db.commit()
        logger.info("Agent version created | id='%s'", version.id)
        return version.id

    # ------------------------------------------------------------------
    # Public API — synchronous; call via anyio.to_thread.run_sync
    # ------------------------------------------------------------------

    def process_with_agent(
        self,
        db: Session,
        agent_type: str,
        instructions: str,
        user_prompt: str,
    ) -> str:
        """
        Runs a synchronous LLM chat completion using the agent's instructions.

        This method is SYNCHRONOUS. Always call it from async code via:
            await anyio.to_thread.run_sync(
                agent_manager.process_with_agent, db, agent_type, instructions, prompt
            )

        Args:
            db:           A plain SQLAlchemy Session (sync).
            agent_type:   Agent identifier ('jd-normalizer', 'resume-comparer', etc.)
            instructions: System prompt / agent instructions.
            user_prompt:  The user-level input to the LLM.

        Returns:
            LLM response as a string.
        """
        if not self.project_client:
            logger.warning("process_with_agent: project_client is None — returning mock.")
            return '{"error": "Project client not initialized"}'

        logger.info("Processing with agent | agent_type='%s'", agent_type)

        agent_id = self._get_agent(db, agent_type, instructions)
        logger.info("Using agent_id='%s'", agent_id)

        openai_client = self.project_client.get_openai_client()

        kwargs = {
            "model": self.deployment_name,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
        }

        try:
            response = openai_client.chat.completions.create(**kwargs)
        except Exception as e:
            error_msg = str(e).lower()
            if "temperature" in error_msg and (
                "unsupported" in error_msg or "not support" in error_msg
            ):
                logger.warning(
                    "Model '%s' doesn't support temperature — retrying without it.",
                    self.deployment_name,
                )
                kwargs.pop("temperature")
                response = openai_client.chat.completions.create(**kwargs)
            else:
                logger.error(
                    "LLM call failed | agent_type='%s' error=%s", agent_type, e,
                    exc_info=True,
                )
                raise

        content = response.choices[0].message.content
        logger.info(
            "Agent response received | agent_type='%s' length=%d",
            agent_type, len(content),
        )
        return content


# Singleton instance
agent_manager = AgentManager()

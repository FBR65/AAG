"""Context-Augmented Generation (CAG) Pipeline"""

import os
import time
import json
from typing import List, Dict, Any, Optional, TypedDict
from dataclasses import dataclass
from datetime import datetime
import uuid
from config.settings import settings
from src.llm_client import get_client


@dataclass
class CAGContext:
    """Context information for CAG"""

    session_id: str
    user_id: Optional[str]
    timestamp: datetime
    conversation_history: List[Dict[str, str]]
    current_state: Dict[str, Any]
    preferences: Dict[str, Any]


@dataclass
class CAGResult:
    """CAG result"""

    context: CAGContext
    augmented_prompt: str
    response: str
    metadata: Dict[str, Any]


class CAGPipeline:
    """Context-Augmented Generation Pipeline"""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.DEFAULT_MODEL
        self.client = get_client()
        self.max_history = 10
        self.context_windows = {}

        # Initialize prompts
        self.setup_prompts()

    def setup_prompts(self):
        """Setup prompt templates"""

        # Context augmentation prompt
        self.context_prompt = """You are a helpful AI assistant with contextual awareness. 
Use the following contextual information to provide better, more relevant responses:

CURRENT CONTEXT:
- Session ID: {session_id}
- Current Time: {timestamp}
- User Preferences: {preferences}
- Current State: {current_state}

CONVERSATION HISTORY:
{conversation_history}

USER QUERY: {query}

Provide a response that takes into account the contextual information above.
Be helpful, accurate, and aware of the conversation flow."""

        # Query analysis prompt
        self.analysis_prompt = """Analyze the following query in the context of the conversation:

QUERY: {query}
CONTEXT: {context}

Determine what additional contextual information would be helpful for answering this query.
Return a JSON object with:
- "needs_context": boolean
- "context_type": ["session", "preferences", "state", "history", "none"]
- "context_description": string explaining what context is needed"""

    def create_context(self, user_id: str = None) -> CAGContext:
        """Create a new context"""
        session_id = str(uuid.uuid4())

        context = CAGContext(
            session_id=session_id,
            user_id=user_id,
            timestamp=datetime.now(),
            conversation_history=[],
            current_state={},
            preferences={},
        )

        self.context_windows[session_id] = context
        return context

    def update_context(
        self,
        session_id: str,
        query: str,
        response: str,
        metadata: Dict[str, Any] = None,
    ):
        """Update context with new conversation"""
        if session_id not in self.context_windows:
            return

        context = self.context_windows[session_id]

        # Add to conversation history
        context.conversation_history.append(
            {"role": "user", "content": query, "timestamp": datetime.now().isoformat()}
        )

        context.conversation_history.append(
            {
                "role": "assistant",
                "content": response,
                "timestamp": datetime.now().isoformat(),
            }
        )

        # Limit history size
        if len(context.conversation_history) > self.max_history * 2:
            context.conversation_history = context.conversation_history[
                -self.max_history * 2 :
            ]

        # Update current state
        if metadata:
            context.current_state.update(metadata)

        # Update timestamp
        context.timestamp = datetime.now()

    def get_context(self, session_id: str) -> Optional[CAGContext]:
        """Get context by session ID"""
        return self.context_windows.get(session_id)

    def analyze_query_needs(self, query: str, context: CAGContext) -> Dict[str, Any]:
        """Analyze what context the query needs"""
        try:
            # Format context for analysis
            conversation_text = ""
            for msg in context.conversation_history[-5:]:  # Last 5 messages
                role = msg["role"]
                content = msg["content"]
                conversation_text += f"{role}: {content}\n"

            context_text = f"""
Session ID: {context.session_id}
Current Time: {context.timestamp.isoformat()}
User Preferences: {json.dumps(context.preferences, indent=2)}
Current State: {json.dumps(context.current_state, indent=2)}
Conversation History:
{conversation_text}
"""

            # Create analysis prompt
            analysis_prompt = self.analysis_prompt.format(
                query=query, context=context_text
            )

            # Get analysis from LLM
            response = self.client.chat_completion(
                [{"role": "user", "content": analysis_prompt}],
                model=self.model_name,
                temperature=0.1,
            )

            # Parse response
            analysis_text = response.choices[0].message.content
            try:
                analysis = json.loads(analysis_text)
                return analysis
            except json.JSONDecodeError:
                # Fallback if JSON parsing fails
                return {
                    "needs_context": True,
                    "context_type": "history",
                    "context_description": "General conversation context",
                }

        except Exception as e:
            # Fallback on error
            return {
                "needs_context": True,
                "context_type": "history",
                "context_description": f"Error analyzing context: {e}",
            }

    def augment_prompt(self, query: str, context: CAGContext) -> str:
        """Augment prompt with context"""
        try:
            # Analyze query needs
            analysis = self.analyze_query_needs(query, context)

            # Format conversation history
            conversation_history = ""
            for msg in context.conversation_history[-4:]:  # Last 4 messages (2 turns)
                role = msg["role"]
                content = msg["content"]
                conversation_history += f"{role}: {content}\n"

            # Create augmented prompt
            augmented_prompt = self.context_prompt.format(
                session_id=context.session_id,
                timestamp=context.timestamp.isoformat(),
                preferences=json.dumps(context.preferences, indent=2),
                current_state=json.dumps(context.current_state, indent=2),
                conversation_history=conversation_history,
                query=query,
            )

            return augmented_prompt

        except Exception as e:
            # Fallback without context
            return f"Please answer the following question: {query}"

    def process_query(
        self, query: str, session_id: str = None, user_id: str = None
    ) -> CAGResult:
        """Process a query with context augmentation"""
        try:
            # Get or create context
            if session_id and session_id in self.context_windows:
                context = self.context_windows[session_id]
            else:
                context = self.create_context(user_id)
                session_id = context.session_id

            # Augment prompt with context
            augmented_prompt = self.augment_prompt(query, context)

            # Get response from LLM
            response = self.client.chat_completion(
                [{"role": "user", "content": augmented_prompt}],
                model=self.model_name,
                temperature=0.7,
            )

            response_text = response.choices[0].message.content

            # Update context with conversation
            self.update_context(session_id, query, response_text)

            # Create result
            result = CAGResult(
                context=context,
                augmented_prompt=augmented_prompt,
                response=response_text,
                metadata={
                    "session_id": session_id,
                    "model": self.model_name,
                    "timestamp": datetime.now().isoformat(),
                    "context_analysis": self.analyze_query_needs(query, context),
                },
            )

            return result

        except Exception as e:
            # Create error result
            if session_id and session_id in self.context_windows:
                context = self.context_windows[session_id]
            else:
                context = self.create_context(user_id)
                session_id = context.session_id

            error_result = CAGResult(
                context=context,
                augmented_prompt=f"Error processing query: {e}",
                response=f"I apologize, but I encountered an error while processing your request: {e}",
                metadata={
                    "session_id": session_id,
                    "model": self.model_name,
                    "timestamp": datetime.now().isoformat(),
                    "error": str(e),
                },
            )

            return error_result

    def update_preferences(self, session_id: str, preferences: Dict[str, Any]):
        """Update user preferences"""
        if session_id in self.context_windows:
            self.context_windows[session_id].preferences.update(preferences)

    def update_state(self, session_id: str, state: Dict[str, Any]):
        """Update current state"""
        if session_id in self.context_windows:
            self.context_windows[session_id].current_state.update(state)

    def get_conversation_history(self, session_id: str) -> List[Dict[str, str]]:
        """Get conversation history for a session"""
        if session_id in self.context_windows:
            return self.context_windows[session_id].conversation_history
        return []

    def clear_context(self, session_id: str):
        """Clear context for a session"""
        if session_id in self.context_windows:
            del self.context_windows[session_id]

    def cleanup_old_contexts(self, max_age_hours: int = 24):
        """Clean up old contexts"""
        cutoff_time = datetime.now().timestamp() - (max_age_hours * 3600)

        sessions_to_remove = []
        for session_id, context in self.context_windows.items():
            if context.timestamp.timestamp() < cutoff_time:
                sessions_to_remove.append(session_id)

        for session_id in sessions_to_remove:
            del self.context_windows[session_id]

        return len(sessions_to_remove)

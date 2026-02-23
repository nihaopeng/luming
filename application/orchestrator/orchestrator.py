"""
Orchestrator for Digital Companion.

This module provides skill orchestration, workflow management,
and result processing for the Digital Companion system.
"""

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from core.event.event_bus import EventBus
from core.memory.memory_manager import MemoryManager
from core.persona.persona_manager import PersonaManager
from core.skills.skill_registry import SkillRegistry
from interaction.models import Message, MessageRole, ModelResponse

logger = logging.getLogger(__name__)


class ExecutionStatus(str, Enum):
    """Execution status enumeration."""
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class SkillExecutionResult:
    """Result of a skill execution."""
    
    success: bool
    output: Optional[Any] = None
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        result = {
            "success": self.success,
        }
        
        if self.output is not None:
            result["output"] = str(self.output)
        
        if self.error:
            result["error"] = self.error
        
        if self.metadata:
            result["metadata"] = self.metadata
        
        return result


@dataclass
class ExecutionResult:
    """Result of an orchestration execution."""
    
    status: ExecutionStatus
    output: Optional[str] = None
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    skill_results: Optional[List[SkillExecutionResult]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        result = {
            "status": self.status.value,
        }
        
        if self.output:
            result["output"] = self.output
        
        if self.error:
            result["error"] = self.error
        
        if self.metadata:
            result["metadata"] = self.metadata
        
        if self.skill_results:
            result["skill_results"] = [
                skill_result.to_dict() for skill_result in self.skill_results
            ]
        
        return result


@dataclass
class WorkflowStep:
    """A step in a workflow."""
    
    name: str
    skill_name: str
    parameters: Dict[str, Any]
    condition: Optional[str] = None
    timeout: int = 30
    retry_count: int = 0
    retry_delay: int = 1
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert step to dictionary."""
        return {
            "name": self.name,
            "skill_name": self.skill_name,
            "parameters": self.parameters,
            "condition": self.condition,
            "timeout": self.timeout,
            "retry_count": self.retry_count,
            "retry_delay": self.retry_delay,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkflowStep":
        """Create step from dictionary."""
        return cls(
            name=data["name"],
            skill_name=data["skill_name"],
            parameters=data.get("parameters", {}),
            condition=data.get("condition"),
            timeout=data.get("timeout", 30),
            retry_count=data.get("retry_count", 0),
            retry_delay=data.get("retry_delay", 1),
        )


@dataclass
class Workflow:
    """A workflow definition."""
    
    name: str
    description: str
    steps: List[WorkflowStep]
    version: str = "1.0.0"
    author: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert workflow to dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "steps": [step.to_dict() for step in self.steps],
            "version": self.version,
            "author": self.author,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Workflow":
        """Create workflow from dictionary."""
        steps = [WorkflowStep.from_dict(step) for step in data.get("steps", [])]
        return cls(
            name=data["name"],
            description=data.get("description", ""),
            steps=steps,
            version=data.get("version", "1.0.0"),
            author=data.get("author"),
        )


class Orchestrator(ABC):
    """Abstract base class for orchestrators."""
    
    def __init__(
        self,
        memory_manager: MemoryManager,
        persona_manager: PersonaManager,
        skill_registry: SkillRegistry,
        event_bus: EventBus,
    ):
        """Initialize the orchestrator.
        
        Args:
            memory_manager: Memory manager instance
            persona_manager: Persona manager instance
            skill_registry: Skill registry instance
            event_bus: Event bus instance
        """
        self.memory_manager = memory_manager
        self.persona_manager = persona_manager
        self.skill_registry = skill_registry
        self.event_bus = event_bus
    
    @abstractmethod
    async def execute_workflow(
        self,
        workflow: Workflow,
        context: Optional[Dict[str, Any]] = None,
    ) -> ExecutionResult:
        """Execute a workflow.
        
        Args:
            workflow: Workflow to execute
            context: Optional execution context
            
        Returns:
            Execution result
        """
        pass
    
    @abstractmethod
    async def execute_skill_chain(
        self,
        skill_chain: List[Dict[str, Any]],
        context: Optional[Dict[str, Any]] = None,
    ) -> ExecutionResult:
        """Execute a chain of skills.
        
        Args:
            skill_chain: List of skill execution definitions
            context: Optional execution context
            
        Returns:
            Execution result
        """
        pass


class SkillOrchestrator(Orchestrator):
    """Skill orchestrator for executing skills and workflows."""
    
    def __init__(
        self,
        memory_manager: MemoryManager,
        persona_manager: PersonaManager,
        skill_registry: SkillRegistry,
        event_bus: EventBus,
        max_concurrent: int = 3,
    ):
        """Initialize the skill orchestrator.
        
        Args:
            memory_manager: Memory manager instance
            persona_manager: Persona manager instance
            skill_registry: Skill registry instance
            event_bus: Event bus instance
            max_concurrent: Maximum concurrent skill executions
        """
        super().__init__(memory_manager, persona_manager, skill_registry, event_bus)
        self.max_concurrent = max_concurrent
        self._execution_semaphore = asyncio.Semaphore(max_concurrent)
    
    async def execute_workflow(
        self,
        workflow: Workflow,
        context: Optional[Dict[str, Any]] = None,
    ) -> ExecutionResult:
        """Execute a workflow.
        
        Args:
            workflow: Workflow to execute
            context: Optional execution context
            
        Returns:
            Execution result
        """
        logger.info(f"Executing workflow: {workflow.name}")
        
        # Publish workflow start event
        self.event_bus.publish(
            event_type="workflow.started",
            data={
                "workflow_name": workflow.name,
                "workflow_version": workflow.version,
                "step_count": len(workflow.steps),
                "context": context,
            },
        )
        
        execution_context = context or {}
        skill_results = []
        workflow_output = []
        
        try:
            # Execute each step in sequence
            for step_index, step in enumerate(workflow.steps):
                logger.info(f"Executing workflow step {step_index + 1}/{len(workflow.steps)}: {step.name}")
                
                # Check condition if present
                if step.condition:
                    if not self._evaluate_condition(step.condition, execution_context):
                        logger.info(f"Skipping step {step.name} due to condition: {step.condition}")
                        continue
                
                # Publish step start event
                self.event_bus.publish(
                    event_type="workflow.step_started",
                    data={
                        "workflow_name": workflow.name,
                        "step_name": step.name,
                        "step_index": step_index,
                        "skill_name": step.skill_name,
                        "parameters": step.parameters,
                    },
                )
                
                # Execute skill with retries
                step_result = await self._execute_skill_with_retry(
                    skill_name=step.skill_name,
                    parameters=step.parameters,
                    timeout=step.timeout,
                    retry_count=step.retry_count,
                    retry_delay=step.retry_delay,
                )
                
                skill_results.append(step_result)
                
                # Update execution context with step result
                execution_context[f"step_{step_index}_result"] = step_result.to_dict()
                execution_context[f"step_{step.name}_result"] = step_result.to_dict()
                
                # Add to workflow output if successful
                if step_result.success and step_result.output:
                    workflow_output.append(step_result.output)
                
                # Publish step completion event
                self.event_bus.publish(
                    event_type="workflow.step_completed",
                    data={
                        "workflow_name": workflow.name,
                        "step_name": step.name,
                        "step_index": step_index,
                        "success": step_result.success,
                        "output": step_result.output,
                        "error": step_result.error,
                    },
                )
                
                # Stop workflow if step failed (unless configured otherwise)
                if not step_result.success:
                    logger.error(f"Workflow step failed: {step.name}")
                    break
            
            # Determine overall workflow status
            all_success = all(result.success for result in skill_results)
            status = ExecutionStatus.SUCCESS if all_success else ExecutionStatus.FAILED
            
            # Combine workflow output
            combined_output = "\n".join(workflow_output) if workflow_output else None
            
            result = ExecutionResult(
                status=status,
                output=combined_output,
                skill_results=skill_results,
                metadata={
                    "workflow_name": workflow.name,
                    "workflow_version": workflow.version,
                    "step_count": len(workflow.steps),
                    "executed_steps": len(skill_results),
                    "context": execution_context,
                },
            )
            
            # Publish workflow completion event
            self.event_bus.publish(
                event_type="workflow.completed",
                data={
                    "workflow_name": workflow.name,
                    "status": status.value,
                    "output": combined_output,
                    "step_results": [r.to_dict() for r in skill_results],
                },
            )
            
            logger.info(f"Workflow completed: {workflow.name} - Status: {status}")
            return result
            
        except Exception as e:
            logger.error(f"Workflow execution failed: {e}", exc_info=True)
            
            # Publish workflow failure event
            self.event_bus.publish(
                event_type="workflow.failed",
                data={
                    "workflow_name": workflow.name,
                    "error": str(e),
                    "executed_steps": len(skill_results),
                },
            )
            
            return ExecutionResult(
                status=ExecutionStatus.FAILED,
                error=str(e),
                skill_results=skill_results,
                metadata={
                    "workflow_name": workflow.name,
                    "executed_steps": len(skill_results),
                },
            )
    
    async def execute_skill_chain(
        self,
        skill_chain: List[Dict[str, Any]],
        context: Optional[Dict[str, Any]] = None,
    ) -> ExecutionResult:
        """Execute a chain of skills.
        
        Args:
            skill_chain: List of skill execution definitions
            context: Optional execution context
            
        Returns:
            Execution result
        """
        logger.info(f"Executing skill chain with {len(skill_chain)} skills")
        
        execution_context = context or {}
        skill_results = []
        chain_output = []
        
        try:
            for skill_index, skill_def in enumerate(skill_chain):
                skill_name = skill_def.get("skill_name")
                parameters = skill_def.get("parameters", {})
                timeout = skill_def.get("timeout", 30)
                
                if not skill_name:
                    logger.warning(f"Skipping skill at index {skill_index}: No skill name")
                    continue
                
                logger.info(f"Executing skill {skill_index + 1}/{len(skill_chain)}: {skill_name}")
                
                # Execute skill
                skill_result = await self._execute_skill(
                    skill_name=skill_name,
                    parameters=parameters,
                    timeout=timeout,
                )
                
                skill_results.append(skill_result)
                
                # Update execution context with skill result
                execution_context[f"skill_{skill_index}_result"] = skill_result.to_dict()
                execution_context[f"skill_{skill_name}_result"] = skill_result.to_dict()
                
                # Add to chain output if successful
                if skill_result.success and skill_result.output:
                    chain_output.append(skill_result.output)
                
                # Stop chain if skill failed (unless configured otherwise)
                if not skill_result.success:
                    logger.error(f"Skill chain interrupted by failed skill: {skill_name}")
                    break
            
            # Determine overall chain status
            all_success = all(result.success for result in skill_results)
            status = ExecutionStatus.SUCCESS if all_success else ExecutionStatus.FAILED
            
            # Combine chain output
            combined_output = "\n".join(chain_output) if chain_output else None
            
            result = ExecutionResult(
                status=status,
                output=combined_output,
                skill_results=skill_results,
                metadata={
                    "skill_count": len(skill_chain),
                    "executed_skills": len(skill_results),
                    "context": execution_context,
                },
            )
            
            logger.info(f"Skill chain completed - Status: {status}")
            return result
            
        except Exception as e:
            logger.error(f"Skill chain execution failed: {e}", exc_info=True)
            return ExecutionResult(
                status=ExecutionStatus.FAILED,
                error=str(e),
                skill_results=skill_results,
            )
    
    async def _execute_skill_with_retry(
        self,
        skill_name: str,
        parameters: Dict[str, Any],
        timeout: int = 30,
        retry_count: int = 0,
        retry_delay: int = 1,
    ) -> SkillExecutionResult:
        """Execute a skill with retry logic.
        
        Args:
            skill_name: Name of the skill to execute
            parameters: Skill parameters
            timeout: Execution timeout in seconds
            retry_count: Number of retry attempts
            retry_delay: Delay between retries in seconds
            
        Returns:
            Skill execution result
        """
        for attempt in range(retry_count + 1):
            try:
                if attempt > 0:
                    logger.info(f"Retry attempt {attempt}/{retry_count} for skill {skill_name}")
                    await asyncio.sleep(retry_delay)
                
                result = await self._execute_skill(skill_name, parameters, timeout)
                
                if result.success or attempt == retry_count:
                    return result
                
                logger.warning(f"Skill execution failed (attempt {attempt + 1}/{retry_count + 1}): {result.error}")
                
            except Exception as e:
                if attempt == retry_count:
                    logger.error(f"Skill execution failed on final attempt: {e}")
                    return SkillExecutionResult(
                        success=False,
                        output=None,
                        error=str(e),
                        metadata={"attempts": attempt + 1},
                    )
                else:
                    logger.warning(f"Skill execution failed (attempt {attempt + 1}/{retry_count + 1}): {e}")
        
        # This should not be reached, but just in case
        return SkillExecutionResult(
            success=False,
            output=None,
            error="Execution failed after all retry attempts",
            metadata={"attempts": retry_count + 1},
        )
    
    async def _execute_skill(
        self,
        skill_name: str,
        parameters: Dict[str, Any],
        timeout: int = 30,
    ) -> SkillExecutionResult:
        """Execute a single skill.
        
        Args:
            skill_name: Name of the skill to execute
            parameters: Skill parameters
            timeout: Execution timeout in seconds
            
        Returns:
            Skill execution result
        """
        async with self._execution_semaphore:
            try:
                # Publish skill execution start event
                self.event_bus.publish(
                    event_type="skill.execution_started",
                    data={
                        "skill_name": skill_name,
                        "parameters": parameters,
                        "timeout": timeout,
                    },
                )
                
                # Execute skill with timeout
                task = asyncio.create_task(
                    self.skill_registry.execute_skill(skill_name, parameters)
                )
                
                try:
                    result = await asyncio.wait_for(task, timeout=timeout)
                except asyncio.TimeoutError:
                    task.cancel()
                    raise TimeoutError(f"Skill execution timed out after {timeout} seconds")
                
                # Publish skill execution completion event
                self.event_bus.publish(
                    event_type="skill.execution_completed",
                    data={
                        "skill_name": skill_name,
                        "success": result.success,
                        "output": result.output,
                        "error": result.error,
                    },
                )
                
                return result
                
            except Exception as e:
                logger.error(f"Skill execution failed: {e}", exc_info=True)
                
                # Publish skill execution failure event
                self.event_bus.publish(
                    event_type="skill.execution_failed",
                    data={
                        "skill_name": skill_name,
                        "error": str(e),
                    },
                )
                
                return SkillExecutionResult(
                    success=False,
                    output=None,
                    error=str(e),
                )
    
    def _evaluate_condition(
        self,
        condition: str,
        context: Dict[str, Any],
    ) -> bool:
        """Evaluate a condition expression.
        
        Args:
            condition: Condition expression
            context: Execution context
            
        Returns:
            True if condition evaluates to true, False otherwise
        """
        try:
            # Simple condition evaluation
            # For now, just check if a context variable exists and is truthy
            if condition.startswith("${") and condition.endswith("}"):
                var_name = condition[2:-1]
                value = context.get(var_name)
                return bool(value)
            
            # More complex evaluation could be added here
            # For now, just return True for simple conditions
            return True
            
        except Exception as e:
            logger.warning(f"Failed to evaluate condition '{condition}': {e}")
            return False
    
    async def execute_conversation_turn(
        self,
        user_message: str,
        model_response: ModelResponse,
        skill_suggestions: Optional[List[Dict[str, Any]]] = None,
    ) -> ExecutionResult:
        """Execute a conversation turn with potential skill execution.
        
        Args:
            user_message: User's message
            model_response: Model's response
            skill_suggestions: Optional skill suggestions from the model
            
        Returns:
            Execution result
        """
        logger.info("Executing conversation turn")
        
        try:
            # Store conversation in memory
            self.memory_manager.add_to_short_term(
                content=user_message,
                metadata={
                    "type": "user_message",
                    "source": "conversation",
                },
            )
            
            self.memory_manager.add_to_short_term(
                content=model_response.content,
                metadata={
                    "type": "assistant_response",
                    "source": "conversation",
                    "model": model_response.model,
                    "provider": model_response.provider.value,
                },
            )
            
            # Check if model suggested skills
            if skill_suggestions:
                logger.info(f"Model suggested {len(skill_suggestions)} skills")
                
                # Execute suggested skills
                skill_results = []
                for suggestion in skill_suggestions:
                    skill_name = suggestion.get("skill_name")
                    parameters = suggestion.get("parameters", {})
                    
                    if skill_name and self.skill_registry.has_skill(skill_name):
                        logger.info(f"Executing suggested skill: {skill_name}")
                        result = await self._execute_skill(skill_name, parameters)
                        skill_results.append(result)
            
            # Publish conversation event
            self.event_bus.publish(
                event_type="conversation.turn_completed",
                data={
                    "user_message": user_message,
                    "assistant_response": model_response.content,
                    "model": model_response.model,
                    "provider": model_response.provider.value,
                    "has_skill_suggestions": bool(skill_suggestions),
                },
            )
            
            return ExecutionResult(
                status=ExecutionStatus.SUCCESS,
                output=model_response.content,
                metadata={
                    "user_message": user_message,
                    "model_response": model_response.to_dict(),
                },
            )
            
        except Exception as e:
            logger.error(f"Conversation turn execution failed: {e}", exc_info=True)
            return ExecutionResult(
                status=ExecutionStatus.FAILED,
                error=str(e),
            )
    
    def load_workflow_from_file(self, file_path: str) -> Workflow:
        """Load workflow from JSON file.
        
        Args:
            file_path: Path to workflow file
            
        Returns:
            Workflow instance
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file content is invalid
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            return Workflow.from_dict(data)
            
        except FileNotFoundError:
            raise FileNotFoundError(f"Workflow file not found: {file_path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in workflow file: {e}")
        except Exception as e:
            raise ValueError(f"Failed to load workflow: {e}")
    
    def save_workflow_to_file(self, workflow: Workflow, file_path: str):
        """Save workflow to JSON file.
        
        Args:
            workflow: Workflow to save
            file_path: Path to save workflow file
            
        Raises:
            IOError: If file cannot be written
        """
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(workflow.to_dict(), f, indent=2, ensure_ascii=False)
            
            logger.info(f"Workflow saved to: {file_path}")
            
        except Exception as e:
            raise IOError(f"Failed to save workflow: {e}")
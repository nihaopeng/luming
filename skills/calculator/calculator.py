#!/usr/bin/env python3
"""Calculator skill implementation."""

import ast
import operator
import math
from typing import Dict, Any


class CalculatorSkill:
    """Calculator skill for basic arithmetic operations."""
    
    def __init__(self):
        """Initialize the calculator skill."""
        # Safe operations for eval
        self.safe_operators = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.Pow: operator.pow,
            ast.Mod: operator.mod,
            ast.UAdd: operator.pos,
            ast.USub: operator.neg,
        }
        
        # Safe functions
        self.safe_functions = {
            'sin': math.sin,
            'cos': math.cos,
            'tan': math.tan,
            'sqrt': math.sqrt,
            'log': math.log,
            'log10': math.log10,
            'exp': math.exp,
            'abs': abs,
            'round': round,
        }
        
        # Safe constants
        self.safe_constants = {
            'pi': math.pi,
            'e': math.e,
        }
    
    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the calculator skill.
        
        Args:
            params: Skill parameters containing 'expression'
            
        Returns:
            Dictionary with result or error message
            
        Raises:
            ValueError: If expression is invalid or unsafe
        """
        if 'expression' not in params:
            return {
                'success': False,
                'error': 'Missing required parameter: expression',
                'result': None,
            }
        
        expression = params['expression']
        
        try:
            # Parse and evaluate the expression safely
            result = self._safe_eval(expression)
            
            return {
                'success': True,
                'result': result,
                'expression': expression,
                'error': None,
            }
            
        except (SyntaxError, ValueError, TypeError, ZeroDivisionError) as e:
            return {
                'success': False,
                'error': f'Calculation error: {str(e)}',
                'result': None,
                'expression': expression,
            }
    
    def _safe_eval(self, expression: str):
        """Safely evaluate a mathematical expression.
        
        Args:
            expression: Mathematical expression as string
            
        Returns:
            Evaluated result
            
        Raises:
            ValueError: If expression contains unsafe operations
            SyntaxError: If expression has syntax errors
        """
        # Parse the expression into an AST
        tree = ast.parse(expression, mode='eval')
        
        # Walk the AST and check for unsafe nodes
        self._check_node(tree.body)
        
        # Evaluate the AST with safe operators and functions
        return self._eval_node(tree.body)
    
    def _check_node(self, node):
        """Check if a node is safe.
        
        Args:
            node: AST node to check
            
        Raises:
            ValueError: If node is unsafe
        """
        # Check node type
        if isinstance(node, ast.Expression):
            self._check_node(node.body)
        elif isinstance(node, ast.BinOp):
            # Check operator
            if type(node.op) not in self.safe_operators:
                raise ValueError(f'Unsafe operator: {type(node.op).__name__}')
            self._check_node(node.left)
            self._check_node(node.right)
        elif isinstance(node, ast.UnaryOp):
            # Check unary operator
            if type(node.op) not in self.safe_operators:
                raise ValueError(f'Unsafe unary operator: {type(node.op).__name__}')
            self._check_node(node.operand)
        elif isinstance(node, ast.Call):
            # Check function call
            if not isinstance(node.func, ast.Name):
                raise ValueError('Unsafe function call')
            if node.func.id not in self.safe_functions:
                raise ValueError(f'Unsafe function: {node.func.id}')
            # Check arguments
            for arg in node.args:
                self._check_node(arg)
        elif isinstance(node, ast.Name):
            # Check variable/constant name
            if node.id not in self.safe_constants:
                raise ValueError(f'Unsafe name: {node.id}')
        elif isinstance(node, ast.Num):
            # Numbers are safe
            pass
        elif isinstance(node, ast.Constant):
            # Constants are safe
            pass
        else:
            # Any other node type is unsafe
            raise ValueError(f'Unsafe node type: {type(node).__name__}')
    
    def _eval_node(self, node):
        """Evaluate a safe AST node.
        
        Args:
            node: AST node to evaluate
            
        Returns:
            Evaluated result
        """
        if isinstance(node, ast.Expression):
            return self._eval_node(node.body)
        elif isinstance(node, ast.BinOp):
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            op = self.safe_operators[type(node.op)]
            return op(left, right)
        elif isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand)
            op = self.safe_operators[type(node.op)]
            return op(operand)
        elif isinstance(node, ast.Call):
            func = self.safe_functions[node.func.id]
            args = [self._eval_node(arg) for arg in node.args]
            return func(*args)
        elif isinstance(node, ast.Name):
            return self.safe_constants[node.id]
        elif isinstance(node, ast.Num):
            return node.n
        elif isinstance(node, ast.Constant):
            return node.value
        else:
            raise ValueError(f'Cannot evaluate node type: {type(node).__name__}')


# Example usage
if __name__ == '__main__':
    calculator = CalculatorSkill()
    
    # Test cases
    test_expressions = [
        '2 + 2',
        '10 * 5',
        '100 / 25',
        '2 ** 8',
        'sin(pi/2)',
        'sqrt(16)',
        'log(e)',
    ]
    
    for expr in test_expressions:
        result = calculator.execute({'expression': expr})
        print(f'{expr} = {result["result"] if result["success"] else result["error"]}')
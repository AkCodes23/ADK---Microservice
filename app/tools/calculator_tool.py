from app.core.tools import tool
import ast
import operator

@tool(name="calculator")
def calculator(expression: str) -> str:
    """
    Safe calculator tool that evaluates mathematical expressions.
    
    Args:
        expression: Mathematical expression as a string (e.g., "2 + 2 * 3")
        
    Returns:
        Result of the calculation
    """
    # Define safe operators
    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }
    
    def eval_expr(node):
        if isinstance(node, ast.Num):
            return node.n
        elif isinstance(node, ast.BinOp):
            return operators[type(node.op)](eval_expr(node.left), eval_expr(node.right))
        elif isinstance(node, ast.UnaryOp):
            return operators[type(node.op)](eval_expr(node.operand))
        else:
            raise ValueError(f"Unsupported operation: {type(node)}")
    
    try:
        parsed = ast.parse(expression, mode='eval')
        result = eval_expr(parsed.body)
        return f"Result: {result}"
    except Exception as e:
        return f"Error calculating '{expression}': {str(e)}"

from app.core.tools import tool
import os
from typing import Optional

@tool(name="read_file")
def read_file(filepath: str, max_lines: Optional[int] = None) -> str:
    """
    Read contents of a file.
    
    Args:
        filepath: Path to the file
        max_lines: Maximum number of lines to read
        
    Returns:
        File contents or error message
    """
    try:
        if not os.path.exists(filepath):
            return f"Error: File '{filepath}' not found"
        
        with open(filepath, 'r', encoding='utf-8') as f:
            if max_lines:
                lines = [f.readline() for _ in range(max_lines)]
                content = ''.join(lines)
            else:
                content = f.read()
        
        return f"Contents of '{filepath}':\n{content}"
    except Exception as e:
        return f"Error reading file '{filepath}': {str(e)}"

@tool(name="write_file")
def write_file(filepath: str, content: str) -> str:
    """
    Write content to a file.
    
    Args:
        filepath: Path to the file
        content: Content to write
        
    Returns:
        Success or error message
    """
    try:
        # Create directory if it doesn't exist
        directory = os.path.dirname(filepath)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        
        return f"Successfully wrote to '{filepath}'"
    except Exception as e:
        return f"Error writing to file '{filepath}': {str(e)}"

@tool(name="list_directory")
def list_directory(dirpath: str = ".") -> str:
    """
    List contents of a directory.
    
    Args:
        dirpath: Path to directory
        
    Returns:
        Directory listing or error message
    """
    try:
        if not os.path.exists(dirpath):
            return f"Error: Directory '{dirpath}' not found"
        
        items = os.listdir(dirpath)
        
        result = f"Contents of '{dirpath}':\n"
        for item in sorted(items):
            full_path = os.path.join(dirpath, item)
            item_type = "DIR" if os.path.isdir(full_path) else "FILE"
            result += f"  [{item_type}] {item}\n"
        
        return result
    except Exception as e:
        return f"Error listing directory '{dirpath}': {str(e)}"

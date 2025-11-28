import sqlite3
from typing import Dict, List, Any, Optional


class SQLiteTool:
    """Tool for interacting with SQLite database."""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._schema_cache = None
    
    def get_schema(self) -> str:
        """Get full database schema using PRAGMA."""
        if self._schema_cache:
            return self._schema_cache
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get all tables
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
        tables = [row[0] for row in cursor.fetchall()]
        
        schema_parts = []
        for table in tables:
            # Get table info
            cursor.execute(f"PRAGMA table_info('{table}');")
            columns = cursor.fetchall()
            
            col_defs = []
            for col in columns:
                col_name = col[1]
                col_type = col[2]
                col_defs.append(f"{col_name} {col_type}")
            
            schema_parts.append(f"{table}({', '.join(col_defs)})")
        
        conn.close()
        
        self._schema_cache = "\n".join(schema_parts)
        return self._schema_cache
    
    def execute_query(self, query: str) -> Dict[str, Any]:
        """
        Execute SQL query and return structured result.
        
        Returns:
            Dict with keys: success, data, columns, error
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute(query)
            rows = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            
            conn.close()
            
            return {
                "success": True,
                "data": rows,
                "columns": columns,
                "error": None
            }
        except Exception as e:
            return {
                "success": False,
                "data": [],
                "columns": [],
                "error": str(e)
            }
    
    def get_table_names(self) -> List[str]:
        """Get all table names in database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
        tables = [row[0] for row in cursor.fetchall()]
        conn.close()
        return tables
    


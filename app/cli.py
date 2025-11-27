"""
ADK CLI - Command Line Interface for Agent Management

A comprehensive CLI tool for managing, testing, and monitoring ADK agents.

Usage:
    python -m app.cli [command] [options]
    
Commands:
    list        List all registered agents
    info        Show detailed agent information
    run         Run an agent with a query
    test        Test agent functionality
    health      Check system health
    config      Manage configuration
    stats       Show system statistics
"""

import argparse
import asyncio
import json
import sys
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field
from enum import Enum

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class OutputFormat(Enum):
    """Output format options."""
    TEXT = "text"
    JSON = "json"
    TABLE = "table"
    YAML = "yaml"


class Colors:
    """ANSI color codes for terminal output."""
    RESET = "\033[0m"
    BOLD = "\033[1m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    
    @classmethod
    def disable(cls):
        """Disable colors (for non-TTY output)."""
        cls.RESET = ""
        cls.BOLD = ""
        cls.RED = ""
        cls.GREEN = ""
        cls.YELLOW = ""
        cls.BLUE = ""
        cls.MAGENTA = ""
        cls.CYAN = ""
        cls.WHITE = ""


@dataclass
class CLIConfig:
    """CLI configuration."""
    output_format: OutputFormat = OutputFormat.TEXT
    verbose: bool = False
    no_color: bool = False
    config_file: Optional[str] = None


class CLIOutput:
    """Handles CLI output formatting."""
    
    def __init__(self, config: CLIConfig):
        self.config = config
        if config.no_color or not sys.stdout.isatty():
            Colors.disable()
    
    def print_header(self, text: str):
        """Print a header."""
        print(f"\n{Colors.BOLD}{Colors.CYAN}{'='*60}{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.CYAN}{text:^60}{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.CYAN}{'='*60}{Colors.RESET}\n")
    
    def print_section(self, title: str):
        """Print a section header."""
        print(f"\n{Colors.BOLD}{Colors.BLUE}▶ {title}{Colors.RESET}")
        print(f"{Colors.BLUE}{'-'*40}{Colors.RESET}")
    
    def print_success(self, message: str):
        """Print a success message."""
        print(f"{Colors.GREEN}✓{Colors.RESET} {message}")
    
    def print_error(self, message: str):
        """Print an error message."""
        print(f"{Colors.RED}✗{Colors.RESET} {message}", file=sys.stderr)
    
    def print_warning(self, message: str):
        """Print a warning message."""
        print(f"{Colors.YELLOW}⚠{Colors.RESET} {message}")
    
    def print_info(self, message: str):
        """Print an info message."""
        print(f"{Colors.BLUE}ℹ{Colors.RESET} {message}")
    
    def print_key_value(self, key: str, value: Any, indent: int = 0):
        """Print a key-value pair."""
        spaces = "  " * indent
        print(f"{spaces}{Colors.CYAN}{key}:{Colors.RESET} {value}")
    
    def print_table(self, headers: List[str], rows: List[List[str]]):
        """Print a formatted table."""
        if not rows:
            print("  No data available")
            return
        
        # Calculate column widths
        widths = [len(h) for h in headers]
        for row in rows:
            for i, cell in enumerate(row):
                if i < len(widths):
                    widths[i] = max(widths[i], len(str(cell)))
        
        # Print header
        header_line = " | ".join(
            f"{Colors.BOLD}{h:<{widths[i]}}{Colors.RESET}"
            for i, h in enumerate(headers)
        )
        print(f"  {header_line}")
        print(f"  {'-+-'.join('-' * w for w in widths)}")
        
        # Print rows
        for row in rows:
            row_line = " | ".join(
                f"{str(cell):<{widths[i]}}"
                for i, cell in enumerate(row)
            )
            print(f"  {row_line}")
    
    def print_json(self, data: Any):
        """Print JSON output."""
        print(json.dumps(data, indent=2, default=str))


class AgentCLI:
    """Main CLI application."""
    
    def __init__(self, config: CLIConfig):
        self.config = config
        self.output = CLIOutput(config)
        self._registry = None
        self._app = None
    
    def _get_registry(self):
        """Lazy load registry."""
        if self._registry is None:
            try:
                from app.core.registry import get_registry
                self._registry = get_registry()
            except ImportError:
                self.output.print_error("Failed to import registry")
                sys.exit(1)
        return self._registry
    
    async def cmd_list(self, category: Optional[str] = None, 
                       status: Optional[str] = None) -> int:
        """List all registered agents."""
        registry = self._get_registry()
        agents = registry.list_agents()
        
        if self.config.output_format == OutputFormat.JSON:
            self.output.print_json([
                {
                    "name": a.name,
                    "description": a.description,
                    "category": a.category,
                    "version": a.version,
                    "capabilities": list(a.capabilities),
                }
                for a in agents
            ])
            return 0
        
        self.output.print_header("Registered Agents")
        
        # Group by category
        by_category: Dict[str, List] = {}
        for agent in agents:
            cat = agent.category or "uncategorized"
            if category and cat.lower() != category.lower():
                continue
            if cat not in by_category:
                by_category[cat] = []
            by_category[cat].append(agent)
        
        if not by_category:
            self.output.print_warning("No agents found matching criteria")
            return 0
        
        for cat, cat_agents in sorted(by_category.items()):
            self.output.print_section(f"{cat.title()} ({len(cat_agents)} agents)")
            
            rows = []
            for agent in sorted(cat_agents, key=lambda a: a.name):
                status_icon = f"{Colors.GREEN}●{Colors.RESET}"
                rows.append([
                    agent.name,
                    agent.version or "1.0.0",
                    (agent.description or "")[:40] + "..." if agent.description and len(agent.description) > 40 else agent.description or "",
                    status_icon
                ])
            
            self.output.print_table(
                ["Name", "Version", "Description", "Status"],
                rows
            )
        
        print(f"\n{Colors.CYAN}Total: {len(agents)} agents{Colors.RESET}")
        return 0
    
    async def cmd_info(self, agent_name: str) -> int:
        """Show detailed information about an agent."""
        registry = self._get_registry()
        
        try:
            agent_meta = registry.get_agent_metadata(agent_name)
        except Exception:
            self.output.print_error(f"Agent '{agent_name}' not found")
            return 1
        
        if self.config.output_format == OutputFormat.JSON:
            self.output.print_json({
                "name": agent_meta.name,
                "description": agent_meta.description,
                "category": agent_meta.category,
                "version": agent_meta.version,
                "capabilities": list(agent_meta.capabilities),
                "dependencies": list(agent_meta.dependencies),
                "config": agent_meta.config,
            })
            return 0
        
        self.output.print_header(f"Agent: {agent_name}")
        
        self.output.print_key_value("Name", agent_meta.name)
        self.output.print_key_value("Description", agent_meta.description or "N/A")
        self.output.print_key_value("Category", agent_meta.category or "N/A")
        self.output.print_key_value("Version", agent_meta.version or "1.0.0")
        
        if agent_meta.capabilities:
            self.output.print_section("Capabilities")
            for cap in sorted(agent_meta.capabilities):
                print(f"  • {cap}")
        
        if agent_meta.dependencies:
            self.output.print_section("Dependencies")
            for dep in sorted(agent_meta.dependencies):
                print(f"  • {dep}")
        
        if agent_meta.config:
            self.output.print_section("Configuration")
            for key, value in agent_meta.config.items():
                self.output.print_key_value(key, value, indent=1)
        
        return 0
    
    async def cmd_run(self, agent_name: str, query: str, 
                      session_id: Optional[str] = None,
                      stream: bool = False) -> int:
        """Run an agent with a query."""
        registry = self._get_registry()
        
        try:
            agent = registry.get_agent(agent_name)
        except Exception as e:
            self.output.print_error(f"Failed to get agent: {e}")
            return 1
        
        if self.config.verbose:
            self.output.print_info(f"Running agent: {agent_name}")
            self.output.print_info(f"Query: {query}")
        
        try:
            from google.adk.runners import Runner
            from google.adk.sessions import InMemorySessionService
            
            session_service = InMemorySessionService()
            runner = Runner(
                agent=agent,
                app_name="adk-cli",
                session_service=session_service
            )
            
            session_id = session_id or f"cli-session-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            session = await session_service.create_session(
                app_name="adk-cli",
                user_id="cli-user",
                session_id=session_id
            )
            
            from google.genai import types
            content = types.Content(
                role="user",
                parts=[types.Part(text=query)]
            )
            
            if stream:
                print(f"\n{Colors.BOLD}Response:{Colors.RESET} ", end="", flush=True)
                async for event in runner.run_async(
                    session_id=session.id,
                    user_id="cli-user",
                    new_message=content
                ):
                    if hasattr(event, 'content') and event.content:
                        for part in event.content.parts:
                            if hasattr(part, 'text') and part.text:
                                print(part.text, end="", flush=True)
                print()
            else:
                response_text = ""
                async for event in runner.run_async(
                    session_id=session.id,
                    user_id="cli-user",
                    new_message=content
                ):
                    if hasattr(event, 'content') and event.content:
                        for part in event.content.parts:
                            if hasattr(part, 'text') and part.text:
                                response_text += part.text
                
                if self.config.output_format == OutputFormat.JSON:
                    self.output.print_json({
                        "agent": agent_name,
                        "query": query,
                        "response": response_text,
                        "session_id": session_id,
                    })
                else:
                    self.output.print_section("Response")
                    print(f"\n{response_text}\n")
            
            return 0
            
        except ImportError as e:
            self.output.print_error(f"ADK not properly installed: {e}")
            return 1
        except Exception as e:
            self.output.print_error(f"Failed to run agent: {e}")
            if self.config.verbose:
                import traceback
                traceback.print_exc()
            return 1
    
    async def cmd_test(self, agent_name: Optional[str] = None,
                       quick: bool = False) -> int:
        """Test agent functionality."""
        registry = self._get_registry()
        
        if agent_name:
            agents_to_test = [agent_name]
        else:
            agents_to_test = [a.name for a in registry.list_agents()]
        
        self.output.print_header("Agent Tests")
        
        results = []
        passed = 0
        failed = 0
        
        for name in agents_to_test:
            try:
                agent_meta = registry.get_agent_metadata(name)
                
                # Basic validation tests
                tests = [
                    ("Has name", bool(agent_meta.name)),
                    ("Has description", bool(agent_meta.description)),
                    ("Has category", bool(agent_meta.category)),
                ]
                
                if not quick:
                    # Try to instantiate agent
                    try:
                        agent = registry.get_agent(name)
                        tests.append(("Can instantiate", True))
                    except Exception:
                        tests.append(("Can instantiate", False))
                
                agent_passed = all(result for _, result in tests)
                
                if agent_passed:
                    passed += 1
                    status = f"{Colors.GREEN}PASS{Colors.RESET}"
                else:
                    failed += 1
                    status = f"{Colors.RED}FAIL{Colors.RESET}"
                
                results.append({
                    "name": name,
                    "status": "pass" if agent_passed else "fail",
                    "tests": tests,
                })
                
                if self.config.verbose:
                    self.output.print_section(f"{name}")
                    for test_name, result in tests:
                        icon = f"{Colors.GREEN}✓{Colors.RESET}" if result else f"{Colors.RED}✗{Colors.RESET}"
                        print(f"  {icon} {test_name}")
                else:
                    print(f"  {status} {name}")
                
            except Exception as e:
                failed += 1
                results.append({
                    "name": name,
                    "status": "error",
                    "error": str(e),
                })
                print(f"  {Colors.RED}ERROR{Colors.RESET} {name}: {e}")
        
        print(f"\n{Colors.BOLD}Results:{Colors.RESET} "
              f"{Colors.GREEN}{passed} passed{Colors.RESET}, "
              f"{Colors.RED}{failed} failed{Colors.RESET}")
        
        if self.config.output_format == OutputFormat.JSON:
            self.output.print_json(results)
        
        return 0 if failed == 0 else 1
    
    async def cmd_health(self) -> int:
        """Check system health."""
        self.output.print_header("System Health Check")
        
        checks = []
        
        # Check registry
        try:
            registry = self._get_registry()
            agent_count = len(registry.list_agents())
            checks.append(("Agent Registry", True, f"{agent_count} agents loaded"))
        except Exception as e:
            checks.append(("Agent Registry", False, str(e)))
        
        # Check config
        try:
            from app.config import Settings
            settings = Settings()
            checks.append(("Configuration", True, "Loaded successfully"))
        except Exception as e:
            checks.append(("Configuration", False, str(e)))
        
        # Check API key
        gemini_key = os.environ.get("GEMINI_API_KEY", "")
        if gemini_key:
            checks.append(("Gemini API Key", True, f"Set ({len(gemini_key)} chars)"))
        else:
            checks.append(("Gemini API Key", False, "Not set"))
        
        # Check Redis (optional)
        try:
            import redis
            r = redis.from_url(os.environ.get("REDIS_URL", "redis://localhost:6379"))
            r.ping()
            checks.append(("Redis", True, "Connected"))
        except Exception:
            checks.append(("Redis", None, "Not available (optional)"))
        
        # Print results
        all_ok = True
        for name, status, message in checks:
            if status is True:
                icon = f"{Colors.GREEN}✓{Colors.RESET}"
            elif status is False:
                icon = f"{Colors.RED}✗{Colors.RESET}"
                all_ok = False
            else:
                icon = f"{Colors.YELLOW}○{Colors.RESET}"
            
            print(f"  {icon} {name}: {message}")
        
        if self.config.output_format == OutputFormat.JSON:
            self.output.print_json([
                {"check": name, "status": status, "message": message}
                for name, status, message in checks
            ])
        
        print()
        if all_ok:
            self.output.print_success("All health checks passed!")
        else:
            self.output.print_warning("Some health checks failed")
        
        return 0 if all_ok else 1
    
    async def cmd_stats(self) -> int:
        """Show system statistics."""
        self.output.print_header("System Statistics")
        
        registry = self._get_registry()
        agents = registry.list_agents()
        
        # Count by category
        categories: Dict[str, int] = {}
        capabilities: Dict[str, int] = {}
        
        for agent in agents:
            cat = agent.category or "uncategorized"
            categories[cat] = categories.get(cat, 0) + 1
            
            for cap in agent.capabilities:
                capabilities[cap] = capabilities.get(cap, 0) + 1
        
        self.output.print_section("Agent Statistics")
        self.output.print_key_value("Total Agents", len(agents))
        self.output.print_key_value("Categories", len(categories))
        self.output.print_key_value("Unique Capabilities", len(capabilities))
        
        self.output.print_section("Agents by Category")
        for cat, count in sorted(categories.items(), key=lambda x: -x[1]):
            bar_len = int(count / len(agents) * 30)
            bar = f"{Colors.CYAN}{'█' * bar_len}{Colors.RESET}{'░' * (30 - bar_len)}"
            print(f"  {cat:20} {bar} {count}")
        
        if capabilities:
            self.output.print_section("Top Capabilities")
            for cap, count in sorted(capabilities.items(), key=lambda x: -x[1])[:10]:
                print(f"  • {cap}: {count} agents")
        
        if self.config.output_format == OutputFormat.JSON:
            self.output.print_json({
                "total_agents": len(agents),
                "categories": categories,
                "capabilities": capabilities,
            })
        
        return 0
    
    async def cmd_config(self, action: str = "show", 
                         key: Optional[str] = None,
                         value: Optional[str] = None) -> int:
        """Manage configuration."""
        if action == "show":
            self.output.print_header("Configuration")
            
            try:
                from app.config import Settings
                settings = Settings()
                
                # Show non-sensitive settings
                self.output.print_key_value("App Name", settings.APP_NAME)
                self.output.print_key_value("Version", settings.APP_VERSION)
                self.output.print_key_value("Debug", settings.DEBUG)
                self.output.print_key_value("Host", settings.HOST)
                self.output.print_key_value("Port", settings.PORT)
                
                # Show API key status (not the key itself)
                if hasattr(settings, 'GEMINI_API_KEY') and settings.GEMINI_API_KEY:
                    self.output.print_key_value("Gemini API Key", "***SET***")
                else:
                    self.output.print_key_value("Gemini API Key", "NOT SET")
                
            except Exception as e:
                self.output.print_error(f"Failed to load config: {e}")
                return 1
        
        elif action == "set":
            if not key or not value:
                self.output.print_error("Both key and value required for 'set' action")
                return 1
            self.output.print_warning("Config modification not implemented (use environment variables)")
            return 0
        
        elif action == "env":
            self.output.print_section("Environment Variables")
            env_vars = [
                "GEMINI_API_KEY",
                "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY",
                "REDIS_URL",
                "DATABASE_URL",
                "LOG_LEVEL",
                "DEBUG",
            ]
            for var in env_vars:
                val = os.environ.get(var, "")
                if val:
                    # Mask sensitive values
                    if "KEY" in var or "PASSWORD" in var or "SECRET" in var:
                        display = f"***SET*** ({len(val)} chars)"
                    else:
                        display = val
                else:
                    display = f"{Colors.YELLOW}NOT SET{Colors.RESET}"
                self.output.print_key_value(var, display)
        
        else:
            self.output.print_error(f"Unknown action: {action}")
            return 1
        
        return 0


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="adk",
        description="ADK CLI - Command Line Interface for Agent Management",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  adk list                          List all agents
  adk list --category ai            List AI agents
  adk info code_assistant           Show agent details
  adk run code_assistant "Write a function"  Run an agent
  adk test                          Test all agents
  adk health                        Check system health
  adk stats                         Show statistics
  adk config show                   Show configuration
        """
    )
    
    # Global options
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable colored output"
    )
    parser.add_argument(
        "-f", "--format",
        choices=["text", "json", "table"],
        default="text",
        help="Output format (default: text)"
    )
    parser.add_argument(
        "--version",
        action="version",
        version="ADK CLI v2.1.0"
    )
    
    # Subcommands
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # list command
    list_parser = subparsers.add_parser("list", help="List registered agents")
    list_parser.add_argument("--category", "-c", help="Filter by category")
    list_parser.add_argument("--status", "-s", help="Filter by status")
    
    # info command
    info_parser = subparsers.add_parser("info", help="Show agent details")
    info_parser.add_argument("agent_name", help="Name of the agent")
    
    # run command
    run_parser = subparsers.add_parser("run", help="Run an agent")
    run_parser.add_argument("agent_name", help="Name of the agent")
    run_parser.add_argument("query", help="Query to send to the agent")
    run_parser.add_argument("--session", "-s", help="Session ID")
    run_parser.add_argument("--stream", action="store_true", help="Stream output")
    
    # test command
    test_parser = subparsers.add_parser("test", help="Test agents")
    test_parser.add_argument("agent_name", nargs="?", help="Agent to test (all if not specified)")
    test_parser.add_argument("--quick", "-q", action="store_true", help="Quick test only")
    
    # health command
    subparsers.add_parser("health", help="Check system health")
    
    # stats command
    subparsers.add_parser("stats", help="Show statistics")
    
    # config command
    config_parser = subparsers.add_parser("config", help="Manage configuration")
    config_parser.add_argument(
        "action",
        choices=["show", "set", "env"],
        default="show",
        nargs="?",
        help="Config action"
    )
    config_parser.add_argument("--key", "-k", help="Config key (for set)")
    config_parser.add_argument("--value", "-V", help="Config value (for set)")
    
    return parser


async def main():
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 0
    
    # Create config
    config = CLIConfig(
        output_format=OutputFormat(args.format),
        verbose=args.verbose,
        no_color=args.no_color,
    )
    
    # Create CLI
    cli = AgentCLI(config)
    
    # Run command
    try:
        if args.command == "list":
            return await cli.cmd_list(
                category=getattr(args, 'category', None),
                status=getattr(args, 'status', None)
            )
        elif args.command == "info":
            return await cli.cmd_info(args.agent_name)
        elif args.command == "run":
            return await cli.cmd_run(
                args.agent_name,
                args.query,
                session_id=getattr(args, 'session', None),
                stream=getattr(args, 'stream', False)
            )
        elif args.command == "test":
            return await cli.cmd_test(
                agent_name=getattr(args, 'agent_name', None),
                quick=getattr(args, 'quick', False)
            )
        elif args.command == "health":
            return await cli.cmd_health()
        elif args.command == "stats":
            return await cli.cmd_stats()
        elif args.command == "config":
            return await cli.cmd_config(
                action=getattr(args, 'action', 'show'),
                key=getattr(args, 'key', None),
                value=getattr(args, 'value', None)
            )
        else:
            parser.print_help()
            return 0
    except KeyboardInterrupt:
        print("\n\nInterrupted")
        return 130


def run():
    """Entry point for console script."""
    sys.exit(asyncio.run(main()))


if __name__ == "__main__":
    run()

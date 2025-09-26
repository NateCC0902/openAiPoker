# OpenAI Poker Bot Project

## Project Overview
A three-layer poker bot system that uses computer vision and OpenAI API to analyze poker games and make automated decisions.

## Architecture

### Layer 1: Vision & Screenshot Analysis
**Purpose**: Capture and analyze game state from screenshots
- **Screenshot Capture**: Take periodic screenshots of poker table
- **OpenAI Vision API Integration**: Send screenshots to OpenAI API for game state extraction
- **Game State Parsing**: Extract key information:
  - Player names and positions
  - Current hands (when visible)
  - Pot size and betting amounts
  - Community cards
  - Player chip stacks
  - Current betting round (preflop, flop, turn, river)
  - Available actions (fold, call, raise, etc.)

### Layer 2: Decision Maker
**Purpose**: Analyze game state and determine optimal poker strategy
- **Game State Analysis**: Process parsed information from Layer 1
- **Poker Strategy Engine**: Implement poker logic and decision making
  - Hand strength evaluation
  - Pot odds calculations
  - Position-based strategy
  - Opponent modeling (when possible)
- **Action Selection**: Determine next move (fold, call, raise amount)
- **Risk Management**: Bankroll management and bet sizing

### Layer 3: Controller
**Purpose**: Execute decisions through mouse and keyboard automation
- **Mouse Control**: Automate mouse movements and clicks
  - Click betting buttons
  - Drag bet sliders
  - Navigate poker interface
- **Keyboard Input**: Enter specific bet amounts and values
- **Action Execution**: Translate Layer 2 decisions into actual game actions
- **Safety Mechanisms**: Prevent accidental large bets or invalid actions

## Project Structure
```
/src
  /vision
    - screenshot.py/js     # Screen capture functionality
    - openai_analyzer.py/js # OpenAI API integration
    - game_parser.py/js    # Parse game state from API response
  
  /decision
    - strategy_engine.py/js # Core poker strategy logic
    - hand_evaluator.py/js  # Hand strength calculations
    - action_selector.py/js # Decision making logic
  
  /controller
    - mouse_control.py/js   # Mouse automation
    - keyboard_input.py/js  # Keyboard automation
    - action_executor.py/js # Execute poker actions
  
  /core
    - game_state.py/js     # Game state data structures
    - config.py/js         # Configuration and settings
    - main.py/js          # Main application loop

/tests
  - Unit tests for each layer
  - Integration tests

/config
  - API keys and configuration files
```

## Development Roadmap

### Phase 1: Foundation
1. Set up project structure and dependencies
2. Implement basic screenshot capture
3. Create OpenAI API integration for vision analysis
4. Define game state data structures

### Phase 2: Vision Layer
1. Implement reliable screenshot capture
2. Integrate OpenAI Vision API
3. Build game state parser
4. Test vision accuracy across different poker sites

### Phase 3: Decision Layer
1. Implement basic poker strategy engine
2. Add hand evaluation logic
3. Create action selection algorithms
4. Add configurable strategy parameters

### Phase 4: Controller Layer
1. Implement mouse control system
2. Add keyboard input functionality
3. Create action execution pipeline
4. Add safety checks and validation

### Phase 5: Integration & Testing
1. Connect all three layers
2. Implement main application loop
3. Add comprehensive testing
4. Performance optimization

### Phase 6: Advanced Features
1. Machine learning for opponent modeling
2. Advanced strategy adjustments
3. Multi-table support
4. Logging and analytics

## Technical Considerations

### Dependencies
- OpenAI API for vision analysis
- Screen capture library (platform-specific)
- Mouse/keyboard automation library
- Image processing capabilities

### Security & Ethics
- Ensure compliance with poker site terms of service
- Implement responsible gambling features
- Secure API key management

### Performance
- Optimize screenshot frequency
- Minimize API calls to reduce costs
- Efficient image processing

## Commands
- Run tests: `npm test` or `python -m pytest`
- Start bot: `npm start` or `python main.py`
- Lint code: `npm run lint` or `ruff check`
# Create the main application entry point
main_js = '''/**
 * Main Sudoku Application Entry Point
 * Initializes the app and coordinates all modules
 */

class SudokuApp {
    constructor() {
        this.solver = new SudokuSolver();
        this.generator = new SudokuGenerator();
        this.gameLogic = null;
        this.uiController = null;
        this.storage = new SudokuStorage();
        this.difficultyManager = new DifficultyManager();
        
        this.currentPuzzle = null;
        this.isInitialized = false;
    }

    /**
     * Initialize the application
     */
    async init() {
        try {
            console.log('🚀 Initializing Sudoku App...');
            
            // Show loading indicator
            this.showLoading(true);
            
            // Initialize core components
            await this.initializeComponents();
            
            // Load saved game state if exists
            await this.loadGameState();
            
            // Set up event listeners
            this.setupEventListeners();
            
            // Start new game if no saved state
            if (!this.currentPuzzle) {
                await this.startNewGame();
            }
            
            // Hide loading indicator
            this.showLoading(false);
            
            this.isInitialized = true;
            console.log('✅ Sudoku App initialized successfully');
            
        } catch (error) {
            console.error('❌ Failed to initialize app:', error);
            this.showError('Failed to initialize game. Please refresh the page.');
        }
    }

    /**
     * Initialize core application components
     */
    async initializeComponents() {
        // Initialize game logic
        this.gameLogic = new GameLogic(this.solver);
        
        // Initialize UI controller
        this.uiController = new UIController(this.gameLogic);
        
        // Initialize puzzle database
        await this.difficultyManager.init();
        
        console.log('📦 Core components initialized');
    }

    /**
     * Set up global event listeners
     */
    setupEventListeners() {
        // Header button events
        document.getElementById('new-game-btn').addEventListener('click', () => {
            this.startNewGame();
        });

        document.getElementById('solve-btn').addEventListener('click', () => {
            this.solvePuzzle();
        });

        document.getElementById('hint-btn').addEventListener('click', () => {
            this.showHint();
        });

        document.getElementById('reset-btn').addEventListener('click', () => {
            this.resetPuzzle();
        });

        // Difficulty selector
        document.getElementById('difficulty-select').addEventListener('change', (e) => {
            this.changeDifficulty(e.target.value);
        });

        // Modal events
        document.getElementById('new-game-modal-btn').addEventListener('click', () => {
            this.hideModal();
            this.startNewGame();
        });

        document.getElementById('close-modal-btn').addEventListener('click', () => {
            this.hideModal();
        });

        // Global keyboard events
        document.addEventListener('keydown', (e) => {
            this.handleKeyboardInput(e);
        });

        // Visibility change (for pausing timer)
        document.addEventListener('visibilitychange', () => {
            if (this.gameLogic) {
                if (document.hidden) {
                    this.gameLogic.pauseTimer();
                } else {
                    this.gameLogic.resumeTimer();
                }
            }
        });

        // Window beforeunload (save state)
        window.addEventListener('beforeunload', () => {
            this.saveGameState();
        });

        console.log('🎮 Event listeners configured');
    }

    /**
     * Start a new game
     */
    async startNewGame() {
        try {
            this.showLoading(true);
            
            const difficulty = document.getElementById('difficulty-select').value;
            console.log(`🎯 Starting new ${difficulty} game...`);
            
            // Get puzzle from difficulty manager
            const puzzleData = await this.difficultyManager.getPuzzle(difficulty);
            
            if (!puzzleData) {
                throw new Error('Failed to load puzzle');
            }
            
            // Initialize game with new puzzle
            this.currentPuzzle = puzzleData;
            this.gameLogic.startNewGame(puzzleData);
            this.uiController.displayPuzzle(puzzleData.puzzle);
            
            // Reset UI state
            this.updateGameInfo();
            this.hideModal();
            
            // Save game state
            this.saveGameState();
            
            console.log(`✅ New ${difficulty} game started (${puzzleData.clues} clues)`);
            
        } catch (error) {
            console.error('❌ Failed to start new game:', error);
            this.showError('Failed to start new game. Please try again.');
        } finally {
            this.showLoading(false);
        }
    }

    /**
     * Solve the current puzzle
     */
    solvePuzzle() {
        if (!this.currentPuzzle || !this.gameLogic) {
            return;
        }

        try {
            console.log('🧠 Solving puzzle...');
            
            // Get the solution
            const solution = this.currentPuzzle.solution;
            
            // Apply solution to game
            this.gameLogic.solvePuzzle(solution);
            this.uiController.displaySolution(solution);
            
            // Show completion modal
            this.showCompletionModal(true);
            
            console.log('✅ Puzzle solved automatically');
            
        } catch (error) {
            console.error('❌ Failed to solve puzzle:', error);
            this.showError('Failed to solve puzzle.');
        }
    }

    /**
     * Show a hint to the player
     */
    showHint() {
        if (!this.gameLogic || !this.currentPuzzle) {
            return;
        }

        try {
            const hint = this.gameLogic.getHint();
            
            if (hint) {
                this.uiController.showHint(hint);
                console.log(`💡 Hint: ${hint.technique} at (${hint.row}, ${hint.col}) = ${hint.value}`);
            } else {
                this.showMessage('No hints available at the moment.');
            }
            
        } catch (error) {
            console.error('❌ Failed to get hint:', error);
            this.showError('Failed to get hint.');
        }
    }

    /**
     * Reset the current puzzle
     */
    resetPuzzle() {
        if (!this.currentPuzzle || !this.gameLogic) {
            return;
        }

        if (confirm('Are you sure you want to reset the puzzle? All progress will be lost.')) {
            console.log('🔄 Resetting puzzle...');
            
            this.gameLogic.resetPuzzle();
            this.uiController.displayPuzzle(this.currentPuzzle.puzzle);
            this.updateGameInfo();
            
            // Save reset state
            this.saveGameState();
            
            console.log('✅ Puzzle reset');
        }
    }

    /**
     * Change difficulty level
     */
    async changeDifficulty(newDifficulty) {
        if (!this.isInitialized) {
            return;
        }

        console.log(`🎚️ Changing difficulty to ${newDifficulty}`);
        
        // Confirm if game is in progress
        if (this.gameLogic && this.gameLogic.hasProgress()) {
            if (!confirm('Changing difficulty will start a new game. Continue?')) {
                // Restore previous selection
                document.getElementById('difficulty-select').value = this.gameLogic.getDifficulty();
                return;
            }
        }

        await this.startNewGame();
    }

    /**
     * Handle keyboard input
     */
    handleKeyboardInput(event) {
        if (!this.uiController || !this.gameLogic) {
            return;
        }

        // Don't handle if modal is open or input is focused
        if (!document.getElementById('game-modal').classList.contains('hidden') ||
            document.activeElement.tagName === 'INPUT' ||
            document.activeElement.tagName === 'SELECT') {
            return;
        }

        const key = event.key;

        // Number keys 1-9
        if (key >= '1' && key <= '9') {
            event.preventDefault();
            this.uiController.handleNumberInput(parseInt(key));
        }
        // Delete/Backspace for erase
        else if (key === 'Delete' || key === 'Backspace') {
            event.preventDefault();
            this.uiController.handleNumberInput(0);
        }
        // Arrow keys for navigation
        else if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(key)) {
            event.preventDefault();
            this.uiController.handleArrowKey(key);
        }
        // Escape to deselect
        else if (key === 'Escape') {
            event.preventDefault();
            this.uiController.clearSelection();
        }
        // Space for hint
        else if (key === ' ') {
            event.preventDefault();
            this.showHint();
        }
        // Enter for new game
        else if (key === 'Enter' && event.ctrlKey) {
            event.preventDefault();
            this.startNewGame();
        }
    }

    /**
     * Update game information display
     */
    updateGameInfo() {
        if (!this.gameLogic) {
            return;
        }

        const timer = document.getElementById('timer');
        const errorCount = document.getElementById('error-count');

        if (timer) {
            timer.textContent = this.gameLogic.getTimeString();
        }

        if (errorCount) {
            const errors = this.gameLogic.getErrorCount();
            const maxErrors = this.gameLogic.getMaxErrors();
            errorCount.textContent = `${errors}/${maxErrors}`;
            
            // Update error styling
            errorCount.className = errors >= maxErrors ? 'error-limit' : '';
        }
    }

    /**
     * Save current game state
     */
    saveGameState() {
        if (!this.gameLogic || !this.currentPuzzle) {
            return;
        }

        try {
            const gameState = {
                puzzle: this.currentPuzzle,
                gameData: this.gameLogic.getGameState(),
                timestamp: Date.now()
            };

            this.storage.saveGameState(gameState);
            console.log('💾 Game state saved');
            
        } catch (error) {
            console.error('❌ Failed to save game state:', error);
        }
    }

    /**
     * Load saved game state
     */
    async loadGameState() {
        try {
            const savedState = this.storage.loadGameState();
            
            if (savedState && savedState.puzzle) {
                console.log('📂 Loading saved game state...');
                
                this.currentPuzzle = savedState.puzzle;
                this.gameLogic.loadGameState(savedState.gameData, savedState.puzzle);
                this.uiController.displayPuzzle(this.gameLogic.getCurrentGrid());
                
                // Update UI
                document.getElementById('difficulty-select').value = savedState.puzzle.difficulty;
                this.updateGameInfo();
                
                console.log('✅ Game state loaded');
                return true;
            }
        } catch (error) {
            console.error('❌ Failed to load game state:', error);
        }
        
        return false;
    }

    /**
     * Show completion modal
     */
    showCompletionModal(autoSolved = false) {
        const modal = document.getElementById('game-modal');
        const title = document.getElementById('modal-title');
        const message = document.getElementById('modal-message');
        const finalTime = document.getElementById('final-time');
        const finalErrors = document.getElementById('final-errors');

        if (autoSolved) {
            title.textContent = 'Puzzle Solved!';
            message.textContent = 'The puzzle has been solved automatically.';
        } else {
            title.textContent = 'Congratulations!';
            message.textContent = 'You successfully solved the puzzle!';
        }

        if (this.gameLogic) {
            finalTime.textContent = this.gameLogic.getTimeString();
            finalErrors.textContent = this.gameLogic.getErrorCount().toString();
        }

        modal.classList.remove('hidden');
    }

    /**
     * Hide modal
     */
    hideModal() {
        const modal = document.getElementById('game-modal');
        modal.classList.add('hidden');
    }

    /**
     * Show loading indicator
     */
    showLoading(show) {
        const loading = document.getElementById('loading');
        if (show) {
            loading.classList.remove('hidden');
        } else {
            loading.classList.add('hidden');
        }
    }

    /**
     * Show error message
     */
    showError(message) {
        alert(`Error: ${message}`);
        // In a production app, you'd use a better error display
    }

    /**
     * Show informational message
     */
    showMessage(message) {
        alert(message);
        // In a production app, you'd use a better message display
    }

    /**
     * Handle game completion
     */
    onGameComplete() {
        console.log('🎉 Game completed!');
        
        // Save completion to statistics
        this.storage.saveGameCompletion({
            difficulty: this.currentPuzzle.difficulty,
            time: this.gameLogic.getElapsedTime(),
            errors: this.gameLogic.getErrorCount(),
            timestamp: Date.now()
        });

        // Show completion modal
        this.showCompletionModal(false);

        // Clear saved game state
        this.storage.clearGameState();
    }

    /**
     * Handle game over (too many errors)
     */
    onGameOver() {
        console.log('💀 Game over!');
        
        alert('Game Over! Too many errors. Starting a new game...');
        this.startNewGame();
    }
}

// Global app instance
let sudokuApp;

// Initialize app when DOM is loaded
document.addEventListener('DOMContentLoaded', async () => {
    console.log('📱 DOM loaded, initializing Sudoku App...');
    
    sudokuApp = new SudokuApp();
    await sudokuApp.init();
    
    // Set up game event handlers
    if (sudokuApp.gameLogic) {
        sudokuApp.gameLogic.onGameComplete = () => sudokuApp.onGameComplete();
        sudokuApp.gameLogic.onGameOver = () => sudokuApp.onGameOver();
        sudokuApp.gameLogic.onGameUpdate = () => sudokuApp.updateGameInfo();
    }
});

// Export for debugging
if (typeof window !== 'undefined') {
    window.sudokuApp = sudokuApp;
}'''

# Save main.js file
with open('main.js', 'w', encoding='utf-8') as f:
    f.write(main_js)

print("✅ Created main.js")
print("🎮 Main App Features:")
print("   - Complete application initialization and coordination")
print("   - Event handling for all user interactions")
print("   - Game state management and persistence")
print("   - Keyboard shortcuts and navigation")
print("   - Error handling and user feedback")
print("   - Auto-save/load functionality")
print("   - Modal and UI state management")
print("   - Integration with all core modules")
import random
import torch
import torch.nn.functional as F
import gymnasium as gym
from rich.progress import Progress
import numpy as np
from typing import Tuple, List, Optional, TYPE_CHECKING
import chess
import sys
import os
import json
import time

# Ensure utils and chess_gym can be found
# Get the absolute path of the project root directory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from MCTS.mcts_node import MCTSNode
from chess_gym.chess_custom import FullyTrackedBoard

if TYPE_CHECKING:
    from MCTS.inference_server import InferenceClient

# --- MCTS Algorithm ---
def _restore_chess_stack(dst: chess.Board, src: chess.Board) -> None:
    """Restore python-chess internal stack state after set_fen().

    This project sometimes calls set_fen() (e.g., for rendering/debug). python-chess resets
    internal history used for repetition detection (move stack + undo stack). When the FEN
    represents the *same* position, it's safe to copy the stacks back from a saved board.
    """
    # Public move stack (list[chess.Move])
    # Filter out None values to prevent AttributeError in repetition checking
    if hasattr(src, "move_stack") and hasattr(dst, "move_stack"):
        dst.move_stack = [move for move in src.move_stack if move is not None]
    # Internal undo stack used by python-chess for pop()/repetition tracking.
    # Name is stable across python-chess versions, but keep this defensive.
    # Filter None values from _stack to prevent AttributeError in repetition checks
    if hasattr(src, "_stack") and hasattr(dst, "_stack"):
        filtered_stack = []
        for item in src._stack:
            if item is None:
                continue
            # Check if it's a tuple/list and if the first element (move) is None
            if isinstance(item, (tuple, list)) and len(item) > 0:
                if item[0] is None:
                    continue
            filtered_stack.append(item)
        dst._stack = filtered_stack

class MCTS:
    def __init__(self,
                 network: Optional[torch.nn.Module],
                 device: torch.device | str,
                 env: gym.Env | None = None, # Keep main env for selection/initial state
                 C_puct: float = 1.41,
                 dirichlet_alpha: float = 0.3,
                 dirichlet_epsilon: float = 0.25,
                 action_space_size: int = 1700,
                 history_steps: int = 8,  # Number of history planes to use when env is None
                 draw_reward: float | None = None,  # If set, use for all draws; else use draw_reward_table when available
                 pre_init_draws: bool = False,  # Pre-init draw terminals (stalemate, insufficient material, etc.). False = revert to only checkmate pre-init.
                 inference_client: Optional["InferenceClient"] = None,
                 draw_reward_table: Optional[dict] = None,  # {termination: {quality: reward}} for position-aware term_val
                 initial_position_quality: Optional[str] = None,  # 'winning'|'losing'|'equal' from White's perspective
                 self_play_dtype: Optional[torch.dtype] = None,  # Dtype for network inference; None = float32
                 min_iterations: Optional[int] = None,  # KLD-gain early stop: never stop before this many sims
                 kld_gain_threshold: Optional[float] = None,  # Stop when KL(prev||cur) of root visits per sim drops below this; None = off
                 kld_check_interval: int = 64,  # Sims between KLD-gain checks
                 kld_patience: int = 2,  # Consecutive checks below the threshold needed to stop
                 ):
        self.network = network
        self.device = torch.device(device)
        self.env = env # If None, board.push() will be used for expansion
        self.C_puct = C_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.action_space_size = action_space_size  # Store action space size
        self.history_steps = max(1, int(history_steps))
        self.draw_reward = draw_reward
        self.pre_init_draws = pre_init_draws
        self.inference_client = inference_client
        self.draw_reward_table = draw_reward_table
        self.initial_position_quality = initial_position_quality
        self.self_play_dtype = self_play_dtype if self_play_dtype is not None else torch.float32
        self.min_iterations = min_iterations
        self.kld_gain_threshold = kld_gain_threshold
        self.kld_check_interval = max(1, int(kld_check_interval))
        self.kld_patience = max(1, int(kld_patience))
        self.last_search_iterations = 0  # Sims actually run by the last search() (early stop may cut it)
        if self.network is None and self.inference_client is None:
            raise ValueError("MCTS requires either a network or an inference client.")
        if self.network is not None:
            self.network.eval()
        
        # Reusable tensor buffer for observation preparation (Phase 3 optimization)
        self._obs_buffer = None
        self._obs_buffer_shape = None

    # --- Virtual Loss Helpers ---

    def _apply_virtual_loss(self, search_path: List[MCTSNode], virtual_loss: float = 1.0):
        """Applies virtual loss to all nodes in search_path to discourage parallel selection."""
        for node in search_path:
            node.N += virtual_loss
            node.W -= virtual_loss  # Pessimistic value

    def _remove_virtual_loss(self, search_path: List[MCTSNode], virtual_loss: float = 1.0):
        """Removes virtual loss from all nodes in search_path before real backprop."""
        for node in search_path:
            node.N -= virtual_loss
            node.W += virtual_loss

    # --- Dynamic Batching ---

    def _get_optimal_batch_size(self, root_node: MCTSNode, max_batch_size: int) -> int:
        """Dynamically determine optimal batch size based on available GPU memory.
        
        Args:
            root_node: Root node of MCTS search (used for observation shape estimation)
            max_batch_size: Maximum batch size from config
            
        Returns:
            Optimal batch size (at least 1, at most max_batch_size)
        """
        if self.inference_client is not None:
            return max_batch_size
        if self.device.type != 'cuda':
            # For CPU/MPS, use smaller batches to avoid memory issues
            return min(max_batch_size, 4)
        
        try:
            # Get current GPU memory usage
            # Only synchronize, don't clear cache on every call (too expensive)
            torch.cuda.synchronize(self.device)
            
            # Get memory info
            allocated = torch.cuda.memory_allocated(self.device)
            reserved = torch.cuda.memory_reserved(self.device)
            total_memory = torch.cuda.get_device_properties(self.device).total_memory
            
            # Calculate free memory (use reserved as it's more conservative)
            free_memory = total_memory - reserved
            
            # Only clear cache if memory is getting tight (>80% used)
            if reserved > total_memory * 0.8:
                torch.cuda.empty_cache()
                torch.cuda.synchronize(self.device)
                reserved = torch.cuda.memory_reserved(self.device)
                free_memory = total_memory - reserved
            
            # Estimate memory per sample:
            # - Observation tensor: (history_steps * channels, board_size, board_size)
            #   For chess: ~(8 * 119, 8, 8) = ~30KB per observation
            # - Network forward pass: depends on model size
            #   Conservative estimate: 50-100MB per sample for forward + backward (though we use no_grad)
            #   With no_grad: ~20-50MB per sample is more realistic
            
            # Get observation shape to estimate more accurately
            try:
                test_obs = self._prepare_observation(root_node)
                if test_obs is not None:
                    obs_size_bytes = test_obs.element_size() * test_obs.nelement()
                    # Estimate network forward pass memory (rough heuristic: 10-20x observation size)
                    # This is conservative - actual depends on network architecture
                    memory_per_sample = obs_size_bytes * 15  # ~15x for network computation
                else:
                    # Fallback estimate
                    memory_per_sample = 50 * 1024 * 1024  # 50MB conservative
            except:
                # Fallback if observation preparation fails
                memory_per_sample = 50 * 1024 * 1024  # 50MB conservative
            
            # Calculate optimal batch size
            # Reserve 20% of free memory for safety
            usable_memory = free_memory * 0.8
            optimal_batch = int(usable_memory / memory_per_sample) if memory_per_sample > 0 else max_batch_size
            
            # Clamp to reasonable bounds
            optimal_batch = max(1, min(optimal_batch, max_batch_size))
            
            return optimal_batch
            
        except Exception as e:
            # Fallback to config value if memory query fails
            return max_batch_size

    # --- MCTS Phases ---

    def _select(self, root_node: MCTSNode) -> Tuple[MCTSNode, List[MCTSNode]]:
        """Phase 1: Selects a leaf node using UCT."""
        node = root_node
        search_path = [node]

        while not node.is_terminal():
            if not node.is_expanded:
                break
            elif not node.children:
                 break
            else:
                node = node.select_child_uct(self.C_puct)
                search_path.append(node)

        leaf_node = node
        return leaf_node, search_path

    # --- Expansion Helper Methods ---

    def _expand_sequential(self, leaf_node: MCTSNode, probs_to_use: torch.Tensor,
                           uniform_prob: float, use_uniform_fallback: bool):
        """Expands leaf node's children using self.env.step(). Requires self.env.

        Assumes leaf_node is not terminal.
        """
        if self.env is None:
             raise RuntimeError("_expand_sequential called but self.env is None.")

        leaf_board = leaf_node.get_board()
        original_fen = leaf_board.fen()
        original_tracker = getattr(leaf_board, 'piece_tracker', None)
        legal_action_ids = list(leaf_board.legal_actions)

        for action_id in legal_action_ids:
            if action_id not in leaf_node.children:
                self.env.board.set_fen(original_fen, original_tracker)
                _restore_chess_stack(self.env.board, leaf_board)
                move = leaf_board.action_id_to_move(action_id)
                if move is None:
                    raise RuntimeError(
                        f"MCTS _expand_sequential: action_id_to_move({action_id}) returned None for legal action, "
                        f"FEN={leaf_board.fen()[:60]}, legal_actions_sample={legal_action_ids[:10]}"
                    )

                try:
                    self.env.step(action_id)
                except Exception as e:
                    print(f"Error stepping primary action_id {action_id} from FEN {original_fen}: {e}")
                    continue

                prior_p = 0.0
                action_id_0based = action_id - 1
                if 0 <= action_id_0based < probs_to_use.shape[0]:
                    prior_p = uniform_prob if use_uniform_fallback else probs_to_use[action_id_0based].item()

                # Use stack=False for MCTS nodes - terminal detection (checkmate/stalemate) works from FEN alone.
                # Repetition detection is not needed in MCTS exploration, only in the actual game.
                child_board = self.env.board.copy(stack=False) if hasattr(self.env.board, "copy") else self.env.board.copy()
                child_node = MCTSNode(
                    board=child_board,
                    parent=leaf_node,
                    prior_p=prior_p,
                    action_id_leading_here=action_id,
                    move_leading_here=move,
                )
                leaf_node.children[action_id] = child_node
                # Pre-initialize terminals by actual result type (checkmate vs draw), not by value.
                term_type, term_name = self._get_terminal_type(child_board)
                high_prior = term_type == 'checkmate' or (term_type == 'draw' and term_name == 'INSUFFICIENT_MATERIAL')
                if high_prior:
                    prior_n = getattr(self, '_search_iterations', 1)
                    if term_name == 'INSUFFICIENT_MATERIAL':
                        term_val = 1.0  # Explicitly ensure opponent's salvaging move is force-selected
                    else:
                        term_val = self._get_term_val(child_board)
                    child_node.W = term_val * prior_n
                    child_node.N = float(prior_n)
                    child_node.is_expanded = True
                elif term_type == 'draw' and self.pre_init_draws:
                    term_val = self._get_term_val(child_board)
                    child_node.W = term_val
                    child_node.N = 1.0
                    child_node.is_expanded = True

        self.env.board.set_fen(original_fen, original_tracker)
        _restore_chess_stack(self.env.board, leaf_board)

    def _expand_parallel(self, leaf_node: MCTSNode, probs_to_use: torch.Tensor,
                         uniform_prob: float, use_uniform_fallback: bool):
        """Expands leaf node's children using board.copy() and board.push().

        Assumes leaf_node is not terminal.
        """
        leaf_board = leaf_node.get_board()
        for action_id in leaf_board.legal_actions:
            action_id_0based = action_id - 1
            prior_p = 0.0
            if 0 <= action_id_0based < probs_to_use.shape[0]:
                prior_p = uniform_prob if use_uniform_fallback else probs_to_use[action_id_0based].item()
            if action_id not in leaf_node.children:
                try:
                    # Use stack=False for MCTS nodes - terminal detection works from FEN alone.
                    # This avoids expensive deep copying of move history during MCTS exploration.
                    sim_board = leaf_board.copy(stack=False) if hasattr(leaf_board, "copy") else leaf_board.copy()
                    move = sim_board.action_id_to_move(action_id)
                    if move is None:
                        raise RuntimeError(
                            f"MCTS _expand_parallel: action_id_to_move({action_id}) returned None for legal action, "
                            f"FEN={leaf_board.fen()[:60]}"
                        )
                    sim_board.push(move)
                    child_node = MCTSNode(
                        board=sim_board,
                        parent=leaf_node,
                        prior_p=prior_p,
                        action_id_leading_here=action_id,
                        move_leading_here=move,
                    )
                    leaf_node.children[action_id] = child_node
                    # Pre-initialize terminals by actual result type (checkmate vs draw), not by value.
                    term_type, term_name = self._get_terminal_type(sim_board)
                    high_prior = term_type == 'checkmate' or (term_type == 'draw' and term_name == 'INSUFFICIENT_MATERIAL')
                    if high_prior:
                        prior_n = getattr(self, '_search_iterations', 1)
                        if term_name == 'INSUFFICIENT_MATERIAL':
                            term_val = 1.0  # Explicitly ensure opponent's salvaging move is force-selected
                        else:
                            term_val = self._get_term_val(sim_board)
                        child_node.W = term_val * prior_n
                        child_node.N = float(prior_n)
                        child_node.is_expanded = True
                    elif term_type == 'draw' and self.pre_init_draws:
                        term_val = self._get_term_val(sim_board)
                        child_node.W = term_val
                        child_node.N = 1.0
                        child_node.is_expanded = True
                except Exception as e:
                    print(f"Error during MCTS board.push expansion for action_id {action_id} from FEN {leaf_board.fen()}: {e}")

    # --- Helper Methods for Batched MCTS ---

    def _get_terminal_type(self, board) -> Tuple[Optional[str], Optional[str]]:
        """Returns (term_type, termination_name): 'checkmate'|'draw'|None, and outcome.termination.name for draws."""
        if not board.is_game_over(claim_draw=True):
            return None, None
        outcome = board.outcome(claim_draw=True)
        if outcome is None:
            return None, None
        if outcome.winner is not None:
            return 'checkmate', None  # Game ended with a winner (1-0 or 0-1)
        term_name = getattr(outcome.termination, 'name', None) or str(outcome.termination)
        return 'draw', term_name

    def _get_term_val(self, board) -> float:
        """Terminal value from previous player's perspective. Uses draw_reward_table when available."""
        from MCTS.training_modules.chess import get_terminal_value_for_mcts
        return get_terminal_value_for_mcts(
            board,
            claim_draw=True,
            draw_reward=self.draw_reward,
            draw_reward_table=self.draw_reward_table,
            initial_position_quality=self.initial_position_quality,
        )

    def _get_terminal_value(self, leaf_node: MCTSNode) -> float:
        """Returns value for terminal node from the previous player's perspective (who just moved)."""
        leaf_board = leaf_node.get_board()
        return self._get_term_val(leaf_board)

    @staticmethod
    def make_history_board(board, history_steps: int):
        """Copy of the game board keeping just the move stack the history planes can use.

        Set it as root_node.history_board: leaves are then observed with the real game
        history (previous positions and repetition counts), like AlphaZero. Without it
        node boards have no move stack and every leaf would be seen with empty history.
        A leaf d plies below the root reads root frames k < history_steps, and frame k
        counts repetitions back to depth k + halfmove clock, so that depth suffices.
        """
        probe = board.copy(stack=history_steps)
        needed = 0
        for depth in range(history_steps):
            needed = max(needed, depth + probe.halfmove_clock)
            if not probe.move_stack:
                break
            probe.pop()
        return board.copy(stack=max(history_steps - 1, needed))

    def _observation_with_history(self, leaf_node: MCTSNode, leaf_board, steps: int) -> np.ndarray:
        """Leaf observation with the real history: root history board + moves down the tree."""
        path = []
        node = leaf_node
        while node.parent is not None:
            path.append(node.move_leading_here)
            node = node.parent
        base = node.history_board
        if base is None or any(move is None for move in path):
            return leaf_board.get_board_vector(history_steps=steps)
        for move in reversed(path):
            base.push(move)
        try:
            return base.get_board_vector(history_steps=steps)
        finally:
            for _ in path:
                base.pop()

    def _prepare_observation(self, leaf_node: MCTSNode, reuse_buffer: bool = True) -> torch.Tensor:
        """Prepares observation tensor for a leaf node. Returns None if terminal."""
        leaf_board = leaf_node.get_board()
        if leaf_board.is_game_over(claim_draw=True):
            return None
        steps = getattr(self.env, 'history_steps', None) if self.env is not None else None
        if steps is None:
            steps = self.history_steps
        obs_vector = self._observation_with_history(leaf_node, leaf_board, steps)
        if not reuse_buffer:
            return torch.from_numpy(obs_vector).to(self.device, dtype=torch.float32)

        # Reuse buffer if shape matches, otherwise create new one (Phase 3 optimization)
        obs_shape = obs_vector.shape
        if self._obs_buffer is None or self._obs_buffer_shape != obs_shape:
            self._obs_buffer = torch.empty(obs_shape, dtype=torch.float32, device=self.device)
            self._obs_buffer_shape = obs_shape

        # Copy data into buffer (more efficient than creating new tensor)
        self._obs_buffer.copy_(torch.from_numpy(obs_vector))
        return self._obs_buffer

    def _expand_node_with_policy(self, leaf_node: MCTSNode, policy_logits: torch.Tensor):
        """Expands a node using policy logits (handles Dirichlet noise)."""
        leaf_board = leaf_node.get_board()
        # Calculate Probabilities (mask illegal moves before softmax)
        legal_actions = list(leaf_board.legal_actions)
        masked_logits = policy_logits.clone()
        masked_logits[:] = float('-inf')
        for aid in legal_actions:
            idx = aid - 1
            if 0 <= idx < masked_logits.shape[0]:
                masked_logits[idx] = policy_logits[idx]
        full_probs = F.softmax(masked_logits, dim=0)
        use_uniform_fallback = False
        uniform_prob = 0.0
        if torch.isnan(full_probs).any():
            num_legal_actions = len(legal_actions)
            uniform_prob = 1.0 / num_legal_actions if num_legal_actions > 0 else 0.0
            use_uniform_fallback = True

        probs_to_use = full_probs
        # Add Dirichlet Noise (only if root node)
        if leaf_node.parent is None and not use_uniform_fallback:
            num_legal = len(legal_actions)
            if num_legal > 1:
                legal_indices = []
                legal_probs = []
                for action_id in legal_actions:
                    if action_id is not None:
                        idx = action_id - 1
                        if 0 <= idx < full_probs.shape[0]:
                            legal_indices.append(idx)
                            legal_probs.append(full_probs[idx].item())
                if legal_indices:
                    noise = np.random.dirichlet([self.dirichlet_alpha] * len(legal_indices))
                    noise_t = torch.tensor(noise, device=self.device, dtype=torch.float32)
                    legal_probs_t = torch.tensor(legal_probs, device=self.device, dtype=torch.float32)
                    combined = (1 - self.dirichlet_epsilon) * legal_probs_t + self.dirichlet_epsilon * noise_t
                    probs_to_use = full_probs.clone()
                    indices_t = torch.tensor(legal_indices, dtype=torch.long, device=self.device)
                    probs_to_use[indices_t] = combined

        # Dispatch to appropriate expansion method
        if self.env is not None:
            self._expand_sequential(leaf_node, probs_to_use, uniform_prob, use_uniform_fallback)
        else:
            self._expand_parallel(leaf_node, probs_to_use, uniform_prob, use_uniform_fallback)
        leaf_node.is_expanded = True

    # --- Main Expansion & Evaluation Method ---

    def _expand_and_evaluate(self, leaf_node: MCTSNode) -> float:
        """Phase 2: Gets value for leaf_node and expands its children.

        Dispatches expansion logic to _expand_sequential (if self.env is not None)
        or _expand_parallel (if self.env is None).
        """
        value = 0.0
        if not leaf_node.is_expanded:
            leaf_board = leaf_node.get_board()

            # 1. Handle Terminal Node
            if leaf_board.is_game_over(claim_draw=True):
                value = self._get_term_val(leaf_board)
                leaf_node.is_expanded = True
                # No expansion needed for terminal nodes
            else:
                # 2. Non-Terminal: Get Network Prediction
                # Use env's configured history_steps if available; otherwise fallback to configured value
                steps = getattr(self.env, 'history_steps', None) if self.env is not None else None
                if steps is None:
                    steps = self.history_steps
                obs_tensor = self._prepare_observation(leaf_node, reuse_buffer=True).unsqueeze(0)
                if self.inference_client is None and obs_tensor.dtype != self.self_play_dtype:
                    obs_tensor = obs_tensor.to(self.self_play_dtype)
                with torch.no_grad():
                    if self.inference_client is not None:
                        policy_logits, value_pred = self.inference_client.predict(obs_tensor)
                    else:
                        policy_logits, value_pred = self.network(obs_tensor)
                # 16-bit inference: do softmax / backup in float32
                policy_logits = policy_logits.float().squeeze(0)
                value_pred = value_pred.float()
                value = value_pred.item() # Use network's value prediction

                # 3. Calculate Probabilities (mask illegal moves before softmax)
                legal_actions = list(leaf_board.legal_actions)
                masked_logits = policy_logits.clone()
                # Initialize all to -inf, then set legal indices to their logits
                masked_logits[:] = float('-inf')
                for aid in legal_actions:
                    idx = aid - 1
                    if 0 <= idx < masked_logits.shape[0]:
                        masked_logits[idx] = policy_logits[idx]
                full_probs = F.softmax(masked_logits, dim=0)
                use_uniform_fallback = False
                uniform_prob = 0.0
                if torch.isnan(full_probs).any():
                    num_legal_actions = len(list(leaf_board.legal_actions))
                    uniform_prob = 1.0 / num_legal_actions if num_legal_actions > 0 else 0.0
                    use_uniform_fallback = True
                    # Keep value = 0.0 if network output unreliable? Or use predicted value?
                    # Let's keep the predicted value unless it's NaN itself (unlikely)

                probs_to_use = full_probs
                # Add Dirichlet Noise (only if root node)
                if leaf_node.parent is None and not use_uniform_fallback:
                    # --- Dirichlet Noise Logic --- (Same as before)
                    num_legal = len(legal_actions)
                    if num_legal > 1:
                        legal_indices = []
                        legal_probs = []
                        for action_id in legal_actions:
                            if action_id is not None:
                                idx = action_id - 1
                                if 0 <= idx < full_probs.shape[0]:
                                    legal_indices.append(idx)
                                    legal_probs.append(full_probs[idx].item())
                        if legal_indices:
                            noise = np.random.dirichlet([self.dirichlet_alpha] * len(legal_indices))
                            noise_t = torch.tensor(noise, device=self.device, dtype=torch.float32)
                            legal_probs_t = torch.tensor(legal_probs, device=self.device, dtype=torch.float32)
                            combined = (1 - self.dirichlet_epsilon) * legal_probs_t + self.dirichlet_epsilon * noise_t
                            probs_to_use = full_probs.clone()
                            indices_t = torch.tensor(legal_indices, dtype=torch.long, device=self.device)
                            probs_to_use[indices_t] = combined

                # 4. Dispatch to appropriate expansion method
                if self.env is not None:
                    # Use sequential method (requires self.env)
                    self._expand_sequential(leaf_node, probs_to_use, uniform_prob, use_uniform_fallback)
                else:
                    # Use parallel-safe method (board.push)
                    self._expand_parallel(leaf_node, probs_to_use, uniform_prob, use_uniform_fallback)

                # 5. Mark expanded after attempting expansion
                leaf_node.is_expanded = True
        else:
            # Leaf was already expanded (e.g. terminal child created during parent expansion)
            leaf_board = leaf_node.get_board()
            if leaf_board.is_game_over(claim_draw=True) and leaf_node.N > 0:
                value = leaf_node.W / leaf_node.N  # Use stored terminal value

        # Return the value obtained from the network (or terminal state)
        return value

    def _backpropagate(self, search_path: List[MCTSNode], value: float, leaf_node_turn: chess.Color):
        """Phase 4: Backpropagates value up the search path.
        
        Note: value is from the previous player's perspective (not leaf_node_turn), as returned by calculate_chess_reward.
        This method converts it to each node's previous player's perspective (not node_turn).
        Since both are "previous player" perspectives, we flip when the current turns differ.
        """
        for node in reversed(search_path):
            node_turn = node.get_board().turn
            # value is from previous player's perspective at leaf (not leaf_node_turn)
            # Convert to previous player's perspective at this node (not node_turn)
            # If current turns are the same, previous turns are the same, so no flip
            current_node_perspective_value = value if node_turn == leaf_node_turn else -value
            node.N += 1
            node.W += current_node_perspective_value

    # --- Batched Search Method ---
    def _search_batched(self, root_node: MCTSNode, batch_size: int) -> int:
        """Performs batch_size MCTS simulations in one batched network call.
        
        Returns the number of simulations actually performed (may be < batch_size if terminal nodes).
        """
        # Phase 1: SELECT - Collect batch_size leaf nodes with virtual loss
        leaves = []
        paths = []
        for _ in range(batch_size):
            leaf, path = self._select(root_node)
            leaves.append(leaf)
            paths.append(path)
            self._apply_virtual_loss(path, virtual_loss=1.0)

        # Phase 2: PREPARE - Prepare observations, track terminals
        obs_tensors = []
        obs_indices = []  # Maps batch index to leaf index
        terminal_values = {}  # leaf_idx -> value
        for i, leaf in enumerate(leaves):
            leaf_board = leaf.get_board()
            if not leaf.is_expanded:
                if leaf_board.is_game_over(claim_draw=True):
                    terminal_values[i] = self._get_terminal_value(leaf)
                    leaf.is_expanded = True
                else:
                    obs_t = self._prepare_observation(leaf, reuse_buffer=False)
                    if obs_t is not None:
                        obs_tensors.append(obs_t)
                        obs_indices.append(i)
            elif leaf_board.is_game_over(claim_draw=True) and leaf.N > 0:
                # Pre-initialized terminal child (stalemate/checkmate found during parent expansion)
                terminal_values[i] = leaf.W / leaf.N

        # Phase 3: EVALUATE - Batched network call for non-terminals
        policy_logits_batch = None
        value_preds_batch = None
        if obs_tensors:
            obs_batch = torch.stack(obs_tensors, dim=0)  # (B, C, H, W)
            if self.inference_client is None and obs_batch.dtype != self.self_play_dtype:
                obs_batch = obs_batch.to(self.self_play_dtype)
            with torch.no_grad():
                if self.inference_client is not None:
                    policy_logits_batch, value_preds_batch = self.inference_client.predict(obs_batch)
                else:
                    policy_logits_batch, value_preds_batch = self.network(obs_batch)
            policy_logits_batch = policy_logits_batch.float()
            value_preds_batch = value_preds_batch.float()

        # Phase 4: EXPAND & BACKPROP - Remove virtual loss, expand, backprop
        obs_index_to_batch = {leaf_idx: batch_idx for batch_idx, leaf_idx in enumerate(obs_indices)}
        for i, (leaf, path) in enumerate(zip(leaves, paths)):
            self._remove_virtual_loss(path, virtual_loss=1.0)
            if i in terminal_values:
                value = terminal_values[i]
            elif i in obs_index_to_batch:
                batch_idx = obs_index_to_batch[i]
                policy_logits = policy_logits_batch[batch_idx]
                value = value_preds_batch[batch_idx].item()
                if not leaf.is_expanded:
                    self._expand_node_with_policy(leaf, policy_logits)
            else:
                # Already expanded; use 0 value (shouldn't happen often)
                value = 0.0
            leaf_turn = leaf.get_board().turn
            self._backpropagate(path, value, leaf_turn)

        return len(leaves)

    # --- KLD-gain early stop (Leela Chess Zero style) ---
    @staticmethod
    def _root_visits(root_node: MCTSNode) -> np.ndarray:
        return np.array([child.N for _, child in sorted(root_node.children.items())], dtype=np.float64)

    def _kld_converged(self, root_node: MCTSNode, previous: Optional[np.ndarray], sims_since: int):
        """(stop?, current visits). Stop once the root visit distribution barely moves per sim."""
        current = self._root_visits(root_node)
        if previous is None or sims_since <= 0 or len(previous) != len(current) or current.sum() <= 0:
            return False, current
        p_old = previous / previous.sum()
        p_new = current / current.sum()
        mask = p_old > 0  # visits only grow, so p_new > 0 wherever p_old > 0
        kl = float(np.sum(p_old[mask] * np.log(p_old[mask] / p_new[mask])))
        return kl / sims_since < self.kld_gain_threshold, current

    # --- Main Search Function ---
    def search(self, root_node: MCTSNode, iterations: int, batch_size: int = 1, progress: Progress | None = None):
        self._search_iterations = iterations  # Used when pre-initializing terminal children (checkmate/stalemate)

        if self.env is not None:
            root_fen = self.env.board.fen()
            if isinstance(self.env.board, FullyTrackedBoard):
                root_piece_tracker = self.env.board.piece_tracker
            # Save the stack from the actual game board (not from root_node, which uses stack=False for performance).
            root_board = self.env.board.copy(stack=True)

        mcts_task_id = None
        if progress is not None:
            mcts_task_id = progress.add_task(f"  ├─ MCTS Sims (0/{iterations})", total=iterations, transient=True, start=False)
            progress.start_task(mcts_task_id)

        early_stop = self.kld_gain_threshold is not None and self.kld_gain_threshold > 0
        min_sims = min(iterations, self.min_iterations or 0)
        kld_previous = None
        kld_last_check = 0
        kld_calm_checks = 0  # consecutive checks below the threshold (one calm check can precede a late shift)
        self.last_search_iterations = iterations

        if batch_size > 1:
            # Batched search path with dynamic batching
            sims_done = 0
            # Calculate optimal batch size once at start (will be recalculated periodically)
            optimal_batch_size = self._get_optimal_batch_size(root_node, batch_size)
            recalc_interval = max(100, optimal_batch_size * 10)  # Recalculate every N simulations or every 10 batches
            
            while sims_done < iterations:
                # Periodically recalculate optimal batch size to adapt to changing memory conditions
                if sims_done > 0 and sims_done % recalc_interval == 0:
                    optimal_batch_size = self._get_optimal_batch_size(root_node, batch_size)
                    recalc_interval = max(100, optimal_batch_size * 10)
                
                # Use dynamic batch size, but don't exceed remaining iterations
                actual_batch = min(optimal_batch_size, iterations - sims_done)
                performed = self._search_batched(root_node, actual_batch)
                sims_done += performed
                if mcts_task_id is not None and progress is not None:
                    progress.update(mcts_task_id, advance=performed, description=f"  ├─ MCTS Sims ({sims_done}/{iterations}) [batch={actual_batch}]")
                if early_stop and sims_done - kld_last_check >= self.kld_check_interval:
                    calm, kld_previous_new = self._kld_converged(root_node, kld_previous, sims_done - kld_last_check)
                    kld_previous, kld_last_check = kld_previous_new, sims_done
                    kld_calm_checks = kld_calm_checks + 1 if calm else 0
                    if kld_calm_checks >= self.kld_patience and sims_done >= min_sims:
                        break
            self.last_search_iterations = sims_done
        else:
            # Sequential search path (original logic)
            for i in range(iterations):
                # Phase 1: Selection
                leaf_node, search_path = self._select(root_node)

                # Phase 2: Expansion & Evaluation
                value = self._expand_and_evaluate(leaf_node)

                # Phase 4: Backpropagation
                leaf_node_turn = leaf_node.get_board().turn
                self._backpropagate(search_path, value, leaf_node_turn)

                if mcts_task_id is not None and progress is not None:
                     progress.update(mcts_task_id, advance=1, description=f"  ├─ MCTS Sims ({i+1}/{iterations})")
                sims_done = i + 1
                self.last_search_iterations = sims_done
                if early_stop and sims_done - kld_last_check >= self.kld_check_interval:
                    calm, kld_previous_new = self._kld_converged(root_node, kld_previous, sims_done - kld_last_check)
                    kld_previous, kld_last_check = kld_previous_new, sims_done
                    kld_calm_checks = kld_calm_checks + 1 if calm else 0
                    if kld_calm_checks >= self.kld_patience and sims_done >= min_sims:
                        break

        if mcts_task_id is not None and progress is not None:
            progress.stop_task(mcts_task_id)
            progress.update(mcts_task_id, visible=False)

        if self.env is not None and isinstance(self.env.board, FullyTrackedBoard):
            self.env.board.set_fen(root_fen, root_piece_tracker)
            _restore_chess_stack(self.env.board, root_board)

    # --- Get Best Move / Policy --- 
    # Shared logic for winning terminals (checkmate, opponent salvaging INSUFFICIENT_MATERIAL) and max-visits selection
    def get_best_action_ids(
        self,
        root_node: MCTSNode,
        winning_terminal_threshold: float = 0.99,
    ) -> List[int]:
        """
        Returns the list of action_ids considered best for selection.
        When winning terminals exist (Q >= threshold): returns those (checkmate or opponent salvaging).
        Otherwise returns action_ids with max visit count.
        Used by get_policy_distribution (temperature=0) and get_best_action_deterministic.
        """
        legal = list(root_node.board.legal_actions)
        if not legal:
            return []
        if not root_node.children:
            return legal

        legal_children = {
            aid: root_node.children[aid]
            for aid in root_node.board.legal_actions
            if aid in root_node.children
        }
        if not legal_children:
            return legal

        # Winning terminals (checkmate or opponent salvaging INSUFFICIENT_MATERIAL)
        winning_action_ids = [
            aid
            for aid, c in legal_children.items()
            if c.is_terminal() and c.N > 0 and c.Q() >= winning_terminal_threshold
        ]
        if winning_action_ids:
            return winning_action_ids

        # Max visits
        max_visits = max(int(c.N) for c in legal_children.values())
        if max_visits < 0:
            return list(legal_children.keys())
        best_action_ids = [
            aid for aid, c in legal_children.items()
            if int(c.N) == max_visits
        ]
        return best_action_ids if best_action_ids else list(legal_children.keys())

    def get_best_action_deterministic(
        self,
        root_node: MCTSNode,
        winning_terminal_threshold: float = 0.99,
    ) -> int | None:
        """
        Returns the best action_id deterministically (smallest action_id among best).
        Ensures mating move and opponent's salvaging INSUFFICIENT_MATERIAL when available.
        Used by diagnostic tests for reproducible evaluation.
        """
        best_ids = self.get_best_action_ids(root_node, winning_terminal_threshold)
        if not best_ids:
            return None
        return min(best_ids)

    def get_best_action(self, root_node: MCTSNode, temperature=0.0) -> int | None:
        """
        Selects the best **action ID** corresponding to a legal move from the
        root node after search, based on visit counts.
        - temperature = 0: Choose the action ID of the most visited legal node.
        - temperature > 0: Sample an action ID from visit counts distribution of legal moves.

        Args:
            root_node: The root node of the MCTS search.
            temperature: Controls exploration in selection. 0 for deterministic.

        Returns:
            The integer action ID (1-based) of the selected best legal move, or None
            if no legal moves exist or the action ID cannot be determined.
        """
        if not root_node.children:
            legal_action_ids = list(root_node.board.legal_actions)
            if not legal_action_ids: return None
            selected_action_id = random.choice(legal_action_ids)
            return selected_action_id

        children_to_consider = {aid: c for aid, c in root_node.children.items() if aid in root_node.board.legal_actions and c.N > 0}

        if not children_to_consider:
            legal_action_ids = list(root_node.board.legal_actions)
            if not legal_action_ids: return None
            selected_action_id = random.choice(legal_action_ids)
            return selected_action_id

        if temperature == 0:
            best_ids = self.get_best_action_ids(root_node, winning_terminal_threshold=0.99)
            best_ids = [aid for aid in best_ids if aid in children_to_consider]
            if not best_ids:
                best_ids = list(children_to_consider.keys())
            return min(best_ids) if best_ids else random.choice(list(children_to_consider.keys()))
        else:
            action_ids = list(children_to_consider.keys())
            visit_counts = np.array([children_to_consider[aid].N for aid in action_ids], dtype=float)
            if temperature < 1e-6: temperature = 1e-6
            visit_counts_temp = visit_counts**(1.0 / temperature)
            sum_counts_temp = np.sum(visit_counts_temp)
            if np.isinf(sum_counts_temp) or sum_counts_temp <= 1e-9 or np.isnan(sum_counts_temp):
                probabilities = np.ones_like(visit_counts) / len(visit_counts)
            else:
                probabilities = visit_counts_temp / sum_counts_temp
            sum_probs = np.sum(probabilities)
            if not np.isclose(sum_probs, 1.0):
                if sum_probs > 1e-9: probabilities /= sum_probs
                else: probabilities = np.ones_like(visit_counts) / len(visit_counts)
            chosen_action_id = np.random.choice(action_ids, p=probabilities)
            return chosen_action_id

    def get_policy_distribution(self, root_node: MCTSNode, temperature: float = 1.0) -> np.ndarray:
        """
        Calculates the MCTS policy distribution (pi) based on visit counts.
        """
        policy_pi = np.zeros(self.action_space_size, dtype=np.float32)
        legal_action_ids = list(root_node.board.legal_actions)
        
        if not root_node.children or not legal_action_ids:
            # No children explored or no legal moves
            num_legal = len(legal_action_ids)
            if num_legal > 0:
                uniform_prob = 1.0 / num_legal
                for action_id in legal_action_ids:
                    if action_id is not None and 1 <= action_id <= self.action_space_size:
                        policy_pi[action_id - 1] = uniform_prob
            return policy_pi
        
        # Filter children to only include legal actions
        legal_children = {aid: root_node.children[aid] for aid in root_node.children.keys() 
                         if aid in legal_action_ids}
        
        if not legal_children:
            # No legal children explored, return uniform over legal moves
            num_legal = len(legal_action_ids)
            if num_legal > 0:
                uniform_prob = 1.0 / num_legal
                for action_id in legal_action_ids:
                    if action_id is not None and 1 <= action_id <= self.action_space_size:
                        policy_pi[action_id - 1] = uniform_prob
            return policy_pi
        
        children_action_ids = list(legal_children.keys())
        visit_counts = np.array([legal_children[aid].N for aid in children_action_ids], dtype=float)
        total_visits = sum(visit_counts)
        
        if total_visits == 0:
            # No visits yet, return uniform over explored legal moves
            num_legal = len(children_action_ids)
            if num_legal > 0:
                uniform_prob = 1.0 / num_legal
                for action_id in children_action_ids:
                    if action_id is not None and 1 <= action_id <= self.action_space_size:
                        policy_pi[action_id - 1] = uniform_prob
            return policy_pi
        
        if temperature == 0:
            best_action_ids = self.get_best_action_ids(root_node, winning_terminal_threshold=0.99)
            # Restrict to explored legal children (get_best_action_ids may return from full legal set)
            best_action_ids = [aid for aid in best_action_ids if aid in legal_children]
            if not best_action_ids:
                best_action_ids = children_action_ids
            prob = 1.0 / len(best_action_ids) if best_action_ids else 0.0
            for action_id in best_action_ids:
                if action_id is not None and 1 <= action_id <= self.action_space_size:
                    policy_pi[action_id - 1] = prob
        else:
            visit_counts_temp = visit_counts**(1.0 / temperature)
            sum_counts_temp = np.sum(visit_counts_temp)
            if np.isinf(visit_counts_temp).any() or sum_counts_temp == 0:
                probabilities = visit_counts / total_visits if total_visits > 0 else np.ones_like(visit_counts) / len(visit_counts)
            else:
                probabilities = visit_counts_temp / sum_counts_temp
            for action_id, prob in zip(children_action_ids, probabilities):
                if action_id is not None and 1 <= action_id <= self.action_space_size:
                    policy_pi[action_id - 1] = prob
        
        # Normalize the policy
        current_sum = np.sum(policy_pi)
        if current_sum > 1e-6:
            policy_pi /= current_sum
        else:
            # Fallback: uniform over legal moves that were explored
            num_legal = len(children_action_ids)
            if num_legal > 0:
                uniform_prob = 1.0 / num_legal
                for action_id in children_action_ids:
                    if action_id is not None and 1 <= action_id <= self.action_space_size:
                        policy_pi[action_id - 1] = uniform_prob
                final_sum = np.sum(policy_pi)
                if final_sum > 1e-6:
                    policy_pi /= final_sum
        
        return policy_pi 
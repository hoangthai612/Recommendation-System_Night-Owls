from __future__ import annotations
from dataclasses import dataclass
from cinerec.data.dataset import InteractionDataset
import math
from typing import List, Sequence, Mapping


@dataclass(frozen = True, slots = True)
class UserEvaluationSpec:
    user_id: int
    excluded_item_ids: frozenset[int]
    candidate_count: int
    initial_history_size: int
    usable_history_size: int
    quality_eligible: bool
    service_eligible: bool

    def __post_init__(self):

        # user_id
        if not isinstance(self.user_id, int) or isinstance(self.user_id, bool):
            raise ValueError("User ID must be a positive integer")
        if self.user_id <= 0:
            raise ValueError("User ID must be a positive integer")
        

        # excluded_item_ids
        if not isinstance(self.excluded_item_ids, frozenset):
            raise ValueError("Excluded item ids must be a frozenset")
        if self.excluded_item_ids:
            if not all((isinstance(item_id, int) and not isinstance(item_id, bool)) for item_id in self.excluded_item_ids):
                raise ValueError("All item ID must be a positive integer")
            if not all(item_id > 0 for item_id in self.excluded_item_ids):
                raise ValueError("All item ID must be a positive integer")

        # candidate_count
        if not isinstance(self.candidate_count, int) or isinstance(self.candidate_count, bool):
            raise ValueError("Candidate count must be a non-negative integer")
        if self.candidate_count < 0:
            raise ValueError("Candidate count must be a non-negative integer")
        


        # initial_history_size
        if not isinstance(self.initial_history_size, int) or isinstance(self.initial_history_size, bool):
            raise ValueError("Initial history size must be a non-negative integer")
        if self.initial_history_size < 0:
            raise ValueError("Initial history size must be a non-negative integer")
        
        # usable_history_size
        if not isinstance(self.usable_history_size, int) or isinstance(self.usable_history_size, bool):
            raise ValueError("Usable history size must be a non-negative integer")
        if self.usable_history_size < 0:
            raise ValueError("Usable history size must be a non-negative integer")
        if self.usable_history_size > self.initial_history_size:
            raise ValueError("Usable history size must not exceed initial history size")
        
        
        # quality eligible
        if not isinstance(self.quality_eligible, bool):
            raise ValueError("Quality eligible must be a boolean value")

        # service eligible
        if not isinstance(self.service_eligible, bool):
            raise ValueError("Service eligible must be a boolean value")
        


@dataclass(frozen = True, slots = True)
class EvaluationPlan:
    protocol_version : str
    metric_definition_versions : tuple[tuple[str, str], ...]
    top_k : int
    relevance_threshold : int | float
    requested_user_ids : tuple[int, ...]
    quality_user_ids : tuple[int, ...]
    service_user_ids : tuple[int,...]
    universe_item_ids : tuple[int, ...]
    users : tuple[UserEvaluationSpec, ...]

    # catalog_fingerprint : str
    # split_fingerprint : str
    # reference_train_fingerprint: str
    # candidates_fingerprint: str
    # cohort_fingerprint: str
    # targets_fingerprint: str
    # comparison_fingerprint: str


    def __post_init__(self):

        # protocol_version
        if not isinstance(self.protocol_version, str):
            raise ValueError("Protocol verison must be a non-empty string")
        if len(self.protocol_version.strip()) == 0:
            raise ValueError("Protocol version must be a non-empty string")
        
        # metric_definition_versions
        if not isinstance(self.metric_definition_versions, tuple):
            raise ValueError("Metric definition versions must be a tuple of tuple of strings")
        if len(self.metric_definition_versions) == 0:
            raise ValueError("Metric definition versions must be a tuple of tuple of strings")
        
        if not all(isinstance(entry, tuple) and len(entry) == 2 for entry in self.metric_definition_versions):
            raise ValueError("All tuples (metric_name, definition_version) must have two items")
        if not all((isinstance(metric_name, str) and isinstance(definition_version, str)) for metric_name, definition_version in self.metric_definition_versions):
            raise ValueError("Metric definition versions must be a tuple of tuple of strings")
        
        if not all(len(metric_name.strip()) > 0 and len(definition_version.strip()) > 0 for metric_name, definition_version in self.metric_definition_versions):
            raise ValueError("Metric name and definition version must be non-empty strings")
        
        has_appeared = set()
        for metric_name, _ in self.metric_definition_versions:
            if metric_name not in has_appeared:
                has_appeared.add(metric_name)
            else:
                raise ValueError(f"{metric_name} has appeared more than one time")
        
        # top_k
        if not isinstance(self.top_k, int) or isinstance(self.top_k, bool):
            raise ValueError("Top K must be a finite positive integer")
        if self.top_k <= 0 or not math.isfinite(self.top_k):
            raise ValueError("Top K must be a finite positive integer")
        

        # relevance_threshold
        if not isinstance(self.relevance_threshold, (float, int)) or isinstance(self.relevance_threshold, bool):
            raise ValueError("Relevance threshold must be a finite non-negative float or integer")
        if self.relevance_threshold < 0.0 or not math.isfinite(self.relevance_threshold):
            raise ValueError("Relevance threshold must be a finite non-negative float or integer")

        
        # requested_user_ids
        if not isinstance(self.requested_user_ids, tuple):
            raise ValueError("Requested user ids must be a non-empty tuple of integers")
        if len(self.requested_user_ids) == 0:
            raise ValueError("Requested user ids must be non-empty")
        if not all(isinstance(id, int) and not isinstance(id, bool) for id in self.requested_user_ids):
            raise ValueError("All User ID must be positive integers")
        if not all(id > 0 for id in self.requested_user_ids):
            raise ValueError("All User ID must be positive integers")
        if len(self.requested_user_ids) != len(set(self.requested_user_ids)):
            raise ValueError("IDs of requested user must not replicate")


        # quality user ids
        if not isinstance(self.quality_user_ids, tuple):
            raise ValueError("Quality user ids must be a tuple of integers")
        if self.quality_user_ids:
            if not all(isinstance(id, int) and not isinstance(id, bool) for id in self.quality_user_ids):
                raise ValueError("All User ID must be positive integers")
            if not all(id > 0 for id in self.quality_user_ids):
                raise ValueError("All User ID must be positive integers")
            
        if len(self.quality_user_ids) != len(set(self.quality_user_ids)):
            raise ValueError("All user ID must not replicate")
        
        requested = set(self.requested_user_ids)

        if not set(self.quality_user_ids).issubset(requested):
            raise ValueError("Quality users must belong to requested users")

        
        # service user ids 
        if not isinstance(self.service_user_ids, tuple):
            raise ValueError("Service user ids must be a tuple")
        if self.service_user_ids:
            if not all(isinstance(id, int) and not isinstance(id, bool) for id in self.service_user_ids):
                raise ValueError("All User ID must be positive integers")
            if not all(id > 0 for id in self.service_user_ids):
                raise ValueError("All User ID must be positive integers")
        if len(self.service_user_ids) != len(set(self.service_user_ids)):
            raise ValueError("All user ID must not replicate")
        
        if not set(self.service_user_ids).issubset(requested):
            raise ValueError("Service users must belong to requested users")
            
        # universe item ids
        if not isinstance(self.universe_item_ids, tuple):
            raise ValueError("Universe item ids must be a tuple")
        
        if len(self.universe_item_ids) == 0:
            raise ValueError("Universe item ids must be a non-empty tuple of positive integers")
        
        if not all(isinstance(id, int) and not isinstance(id, bool) for id in self.universe_item_ids):
            raise ValueError("All Item ID must be positive integers")
        if not all(id > 0 for id in self.universe_item_ids):
            raise ValueError("All Item ID must be positive integers")
        
        if len(self.universe_item_ids) != len(set(self.universe_item_ids)):
            raise ValueError("Item ID in universe must not replicate")
        
        # users
        if not isinstance(self.users, tuple):
            raise ValueError("Users must be a tuple of UserEvaluationSpec objects")
        if not self.users:
            raise ValueError("User Spec is empty")
        if not all(isinstance(user, UserEvaluationSpec) for user in self.users):
            raise ValueError("All users must be UserEvaluationSpec")
        
        user_evaluation_spec = {}
        for user in self.users:
            if not isinstance(user.user_id, int) or isinstance(user.user_id, bool) or user.user_id <= 0:
                raise ValueError("User spec ID must be a positive integer")
            if user.user_id in user_evaluation_spec:
                raise ValueError("User spec replicate")
            else:
                user_evaluation_spec[user.user_id] = user

        if set(user_evaluation_spec) != set(self.requested_user_ids):
            raise ValueError("User specs must match requested users exactly")
        

@dataclass(frozen = True, slots = True)
class EvaluationTargets:
    positives_by_user: tuple[tuple[int, frozenset[int]], ...]
    heldout_item_ids_by_user: tuple[tuple[int, frozenset[int]], ...]


    def __post_init__(self):
        if not isinstance(self.positives_by_user, tuple):
            raise ValueError("Positives by user must be a tuple")
        if len(self.positives_by_user) == 0:
            raise ValueError("Positive by user is empty")
        
        positive_user_ids = set()
        for entry in self.positives_by_user:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise ValueError("Each positive entry must be a tuple of (user_id, item_ids)")
            user_id, item_ids = entry
            if not isinstance(user_id, int) or isinstance(user_id, bool):
                raise ValueError("User ID must be a positive integer")
            if user_id <= 0:
                raise ValueError("User ID must be a positive integer")
            if user_id in positive_user_ids:
                raise ValueError("Duplicate user ID in positives_by_user")
            positive_user_ids.add(user_id)
            if not isinstance(item_ids, frozenset):
                raise ValueError("Positive items of users must be a frozenset of positive integer")
            if item_ids:
                if not all(isinstance(item_id, int) and not isinstance(item_id, bool) for item_id in item_ids):
                    raise ValueError("Item ID must be a positive integer")
                if not all(item_id > 0 for item_id in item_ids):
                    raise ValueError("Item ID must be a finite positive integer")
                
        
        if not isinstance(self.heldout_item_ids_by_user, tuple):
            raise ValueError("Heldout item ids by user must be a tuple")
        if len(self.heldout_item_ids_by_user) == 0:
            raise ValueError("Heldout item ids by user is empty")
        
        heldout_user_ids = set()
        for entry in self.heldout_item_ids_by_user:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise ValueError("Each heldout entry must be a tuple of (user_id, item_ids)")
            user_id, item_ids = entry
            if not isinstance(user_id, int) or isinstance(user_id, bool):
                raise ValueError("User ID must be a positive integer")
            if user_id <= 0:
                raise ValueError("User ID must be a positive integer")
            if user_id in heldout_user_ids:
                raise ValueError("Duplicate user ID in heldout_item_ids_by_user")
            heldout_user_ids.add(user_id)
            if not isinstance(item_ids, frozenset):
                raise ValueError("Positive items of users must be a frozenset of positive integer")
            if item_ids:
                if not all(isinstance(item_id, int) and not isinstance(item_id, bool) for item_id in item_ids):
                    raise ValueError("Item ID must be a positive integer")
                if not all(item_id > 0 for item_id in item_ids):
                    raise ValueError("Item ID must be a finite positive integer")

        if positive_user_ids != heldout_user_ids:
            raise ValueError("Positive and heldout entries must cover the same users")
        heldout_by_user = dict(self.heldout_item_ids_by_user)
        for user_id, item_ids in self.positives_by_user:
            if not item_ids.issubset(heldout_by_user[user_id]):
                raise ValueError(f"Positive items for user {user_id} must belong to their heldout items")
        



def build_evaluation_plan(
        reference_train: InteractionDataset,
        test_data: InteractionDataset,
        *,
        protocol_version: str,
        metric_definition_versions: Mapping[str, str],
        top_k: int,
        relevance_threshold: int | float = 4.0,
        requested_user_ids: Sequence[int] | None = None,
        universe_item_ids: Sequence[int] | None = None
) -> tuple[EvaluationPlan, EvaluationTargets]:
    
    
    # I. Check train and test data have the same catalog.

    if not isinstance(reference_train, InteractionDataset):
        raise ValueError("Reference train is not valid")
    
    if not isinstance(test_data, InteractionDataset):
        raise ValueError("Test data is not valid")
    
    catalog_train_users = []
    catalog_train_items = []
    catalog_test_users = []
    catalog_test_items = []

    
    for user in reference_train.users:
        catalog_train_users.append(user.user_id)
    
    for movie in reference_train.movies:
        catalog_train_items.append(movie.item_id)
    
    for user in test_data.users:
        catalog_test_users.append(user.user_id)
    
    for movie in test_data.movies:
        catalog_test_items.append(movie.item_id)
    
    if catalog_train_users != catalog_test_users:
        raise ValueError("Users in catalog of train and test are not unique")
    if catalog_train_items != catalog_test_items:
        raise ValueError("Movies in catalog of train and test are not unique")
    
    user_item_in_train = set()
    user_item_in_test = set()

    for interaction in reference_train.interactions:
        user_item_in_train.add((interaction.user_id, interaction.item_id))
    
    for interaction in test_data.interactions:
        user_item_in_test.add((interaction.user_id, interaction.item_id))
    
    if len(user_item_in_train & user_item_in_test) >= 1:
        raise ValueError("Data leakage from test to train")
    


    # II. collect and categorize, each user has evaluated which movies ?

    train_seen = {}         # Mapping -> user_id: [movies_id which the user has evaluated].
    for interaction in reference_train.interactions:
        if interaction.user_id not in train_seen:
            train_seen[interaction.user_id] = {interaction.item_id}
        else:
            train_seen[interaction.user_id].add(interaction.item_id)
    
    
    # III. Mapping test by user -> user_id : interactions of the user.

    test_by_user = {}
    for interaction in test_data.interactions:
        if interaction.user_id not in test_by_user:
            test_by_user[interaction.user_id] = [interaction]
        else:
            test_by_user[interaction.user_id].append(interaction)
    
    # IV. Select users whom requested to be evaluated.

    requested_users = tuple()
    if requested_user_ids is None:
        requested_users = tuple(sorted(test_by_user.keys()))
    else:
        requested_users = tuple(requested_user_ids)

    if len(requested_users) == 0:
        raise ValueError("Requested users list is empty")
    
    set_of_catalog_test_users = set(catalog_test_users)
    for user_id in requested_users:
        if not isinstance(user_id, int) or isinstance(user_id, bool):
            raise ValueError("User ID must be a positive integer")
        if user_id <= 0:
            raise ValueError("User ID must be a positive integer")

        if user_id not in set_of_catalog_test_users:
            raise ValueError(f"{user_id} not in catalog of test data")
    
    if len(requested_users) != len(set(requested_users)):
        raise ValueError("Duplicate users")
    


    # V. Select the universe movies - The group of movies which will be used in an evaluation stage.
    
    universe_items = tuple()
    if universe_item_ids is None:
        universe_items = tuple(sorted({interaction.item_id for interaction in reference_train.interactions}))
    else:
        universe_items = tuple(universe_item_ids)
    
    if len(universe_items) == 0:
        raise ValueError("Universe items list is empty")

    if not all(isinstance(item_id, int) and not isinstance(item_id, bool) for item_id in universe_items):
        raise ValueError("All item ids must be a positive integer")
    if not all(item_id > 0 for item_id in universe_items):
        raise ValueError("All item ids must be a positive integer")
    if len(set(universe_items)) != len(universe_items):
        raise ValueError("Duplicate item_id in universe items")
    if not all(item_id in catalog_test_items for item_id in universe_items):
        raise ValueError("There is at least one item_id that not in catalog test items")


    # VI. Mapping user_id: total_candidates.

    candidates_count_by_users = {}
    for user_id in requested_users:
        if user_id not in candidates_count_by_users:
            candidates_count_by_users[user_id] = len(set(universe_items) - set(train_seen[user_id])) if user_id in train_seen else len(set(universe_items))
    
    positives = {}  # user_id: [item_ids].
    heldout = {}    # user_id: [item_ids].

    for user_id in requested_users:
        positives[user_id] = []
        heldout[user_id] = set()
        user_movie_candidates = set(universe_items) - train_seen.get(user_id, set())

        for interaction in test_by_user.get(user_id, []):
            heldout[user_id].add(interaction.item_id)
            if interaction.rating >= relevance_threshold and interaction.item_id in user_movie_candidates:
                positives[user_id].append(interaction.item_id)
        

    # VII. Create EvaluationTargets.
    evaluation_targets = EvaluationTargets(
        positives_by_user = tuple((user_id, frozenset(positives[user_id])) for user_id in requested_users),
        heldout_item_ids_by_user = tuple((user_id, frozenset(heldout[user_id])) for user_id in requested_users)
    )



    # VIII. Create UserEvaluationSpec
    users = []
    for user_id in requested_users:
        history = train_seen.get(user_id, set())
        current_user_evaluation_spec = UserEvaluationSpec(
            user_id = user_id,
            excluded_item_ids = frozenset(history),
            candidate_count = candidates_count_by_users[user_id],
            initial_history_size = len(history),
            usable_history_size = len(history & set(universe_items)),
            quality_eligible = bool(positives[user_id]),
            service_eligible = candidates_count_by_users[user_id] >= top_k,
        )

        users.append(current_user_evaluation_spec)
    
    current_quality_user_ids = []
    for user_id in positives:
        if positives[user_id]:
            current_quality_user_ids.append(user_id)

    current_service_user_ids = []
    for user_id in candidates_count_by_users:
        if candidates_count_by_users[user_id] >= top_k:
            current_service_user_ids.append(user_id)
    

    current_evaluation_plan = EvaluationPlan(
        protocol_version = protocol_version,
        metric_definition_versions = tuple((string, metric_definition_versions[string]) for string in metric_definition_versions),
        top_k = top_k,
        relevance_threshold = relevance_threshold,
        requested_user_ids = requested_users,
        quality_user_ids = tuple(current_quality_user_ids),
        service_user_ids = tuple(current_service_user_ids),
        universe_item_ids = universe_items, 
        users = tuple(users)
    )

    return (current_evaluation_plan, evaluation_targets)


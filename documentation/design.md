# Design documentation 

## Database schema 
![db_schema](/documentation/database_schema.png)
Description of each table (what is stored, for what purpose...)

*specs*:    
- spec_id (uuid): unique identifier generated
- created_at (timestamptz): Timestamp of when the spec was registered in the database
- adapter_name (text): Name of the adapter being used (e.g. dummy or ecr)
- backbone_name (text): name of the specific model backbone used in the adpter (e.g. "linear" in dummy)  
- raw_config (jsonb): the full raw specification stored as a JSON blob   
- config_hash (text): a cryptographic hash of the configuration to uniquely identify and track this exact setup (computed from the row file)  

This table stores the high-level experiment configuration provided by the user via the YAML file/dashboard's form. 

*job_results*:
- job_id (uuid): unique identifier generated for this specific execution 
- spec_id (uuid): links this result back to its parent configuration in the `specs` table
- train_seed (int): the specific training seed used for this run 
- status (text): execution status of the job, is basically an enum that has not been enforced. Can take the floowing values : "completed", "failed", 
- checkpoint_hash (text): hash identifying the saved model checkpoint artifact (that is directly stored in the AI-Lab cluster)
- split_hash (text): in case a split seed is used, an hash identifying the exact dataset train/test split seed used
- metrics_blob (jsonb): flexible storage for evaluation metrics and results 
- created_at (timestamptz): timestamp of when the job result was recorded

This table stores the output of individual training runs for specific training seeds. 

*experiments*:
- experiment_id (uuid):
- spec_id (uuid):
- status (text):
- stopping (jsonb):
- resources (jsonb):
- cancel_requested (boolean):
- lease_holder (text):
- lease_expires_at (timestamptz):
- stop_info (jsonb):
- created_at (timestamptz):
- completed_at (timestamptz):

This table

*experiments_decision*: 
- decision_id (uuid):
- experiment_id (uuid):
- payload (jsonb):
- created_at (timestamptz):

This table 

*experiment_jobs*:
- id (uuid):
- experiment_id (uuid):
- train_seed (int):
- attempt (int):
- status (text):
- result_blob (jsonb):
- created_at (timestamptz):

This table 

*ledger_entries*:
- sequence_id (bigserial): strictly sequential (and auto-incremental), allows to know that for instance entry #5 must point to entry #4 via prev_hash. Exists for database performance, concurrency and canonical ordering purposes. For instance, concurrency wise, this database sequence acts as atomic gatekeeper, if two jobs or actions are run simultaneously.  
- entry_id (uuid): unique identifier for the ledger entry, useful for external API references if needed
- timestamp (timestamptz): the exact time the ledger entry was appended
- event_type (text): should behave as an enum, categorizes what happened, e.g "REGISTER_SPEC"... 
- payload (jsonb): data snapshot being recorded, can be a copy of the spec ID, resukt status, etc 
- prev_hash (text): cryptographic hash of the preceding row in the ledger (sequence_id - 1), makes the blockchain 
- current_has (text): The cryptographic hash calculated from combining prev_hash + payload + timestamp. If anyone alters a past row in the database, this hash won't match anymore, instantly exposing the tampering

This table is a ledger (= a digital record of all logs, each new row is linked to the previous one using cryptography, making past entries nearly impossible to change). Part of the security aspect of the project. 
It's not directly linked to the rest of the schema for several reasons : 
- immutability: entries are append-only, a foreign key constraint with cascade options could delete an entry and break the historical trail. 
- ledger tracks all kind of events, some of them might not map to a row in an another table like `specs`   
However, it is still tied to the database via its payload (that should include the spec_id or config_hash)


## Azure 

## Key components 

### Agent 

**Beware** : this is not an AI agent, it means : ""

### Adapters 



## Workflow 

## Singularity 

What we use to create containers/image to run on the clusters of AI-lab (to polish/not sure...)
Singularity itself always runs on the node, inside the batch script ??

## 3 main axes 

Recap the features implemented for each part of the project + various remarks (for instance what is lacking, ideas for potential further development)

### Scalability 
### Usability 
### Security 
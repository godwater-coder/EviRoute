"""Translate the official LightRAG JSON extraction format into Ollama constraints."""
EXTRACTION_SCHEMA={
 'type':'object',
 'properties':{
  'entities':{'type':'array','maxItems':8,'items':{'type':'object','properties':{
   'name':{'type':'string','maxLength':64},'type':{'type':'string','maxLength':64},'description':{'type':'string','maxLength':180}},
   'required':['name','type','description']}},
  'relationships':{'type':'array','maxItems':8,'items':{'type':'object','properties':{
   'source':{'type':'string','maxLength':64},'target':{'type':'string','maxLength':64},'keywords':{'type':'string','maxLength':96},'description':{'type':'string','maxLength':180}},
   'required':['source','target','keywords','description']}}
 },'required':['entities','relationships']}
def native_provider(calls):
 async def complete(prompt,system_prompt=None,history_messages=None,**kwargs):
  if system_prompt and 'responsible for extracting entities and relationships' in system_prompt.lower():
   kwargs['ollama_format']=EXTRACTION_SCHEMA
  return await calls.llm(prompt,system_prompt=system_prompt,history_messages=history_messages,**kwargs)
 return complete

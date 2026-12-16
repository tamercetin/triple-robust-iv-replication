-- Validate external PDF link annotations in a paired pdfLaTeX build.
-- texlua tools/check_pdf_links.lua main.pdf online_appendix_revised.pdf [links.tsv]
local left, right, report = arg[1], arg[2], arg[3]
if not left or not right then
  io.stderr:write("Usage: texlua check_pdf_links.lua main.pdf online_appendix_revised.pdf [links.tsv]\n")
  os.exit(2)
end

local function normalize(path)
  path = path:gsub("\\", "/")
  local absolute, parts = path:sub(1, 1) == "/", {}
  for part in path:gmatch("[^/]+") do
    if part == ".." and #parts > 0 and parts[#parts] ~= ".." then
      table.remove(parts)
    elseif part ~= "." then
      table.insert(parts, part)
    end
  end
  return (absolute and "/" or "") .. table.concat(parts, "/")
end

local function load_pdf(path)
  path = normalize(path)
  local doc = assert(pdfe.open(path), "Could not open " .. path)
  local pages, number_by_object = pdfe.pagestotable(doc), {}
  for number, page in ipairs(pages) do number_by_object[page[3]] = number end
  local destinations = {}
  local function walk(node)
    if node.Names then
      for i = 1, #node.Names, 2 do
        local name, value = node.Names[i], node.Names[i+1]
        local location = pdfe.type(value) == "pdfe.array" and value or value.D
        if location then
          local _, _, page_object = pdfe.getfromarray(location, 1)
          destinations[name] = number_by_object[page_object]
        end
      end
    end
    if node.Kids then
      for i = 1, #node.Kids do walk(node.Kids[i]) end
    end
  end
  local names = pdfe.getcatalog(doc).Names
  assert(names and names.Dests, "No PDF destination name tree in " .. path)
  walk(names.Dests)
  return {path=path, dir=path:match("^(.*[/])") or "", doc=doc, pages=pages, dest=destinations}
end

local function external_target(action)
  if action.S == "GoToR" then
    local f = action.F
    if pdfe.type(f) == "pdfe.dictionary" then f = f.UF or f.F end
    return true, f, action.D
  end
  if action.S == "URI" and type(action.URI) == "string" then
    local uri = action.URI
    if uri:match("^[%w+%.%-]+:") or uri:match("^//") then return false end
    local f, name = uri:match("^([^#]+)#?(.*)$")
    if f and f:lower():match("%.pdf$") then return true, f, name end
  end
  return false
end

local pair, failures = {load_pdf(left), load_pdf(right)}, 0
local out
if report then
  out = assert(io.open(report,"w"))
  out:write("source_pdf\tsource_page\taction\ttarget_file\tdestination\ttarget_page\tstatus\n")
end
for i, current in ipairs(pair) do
  local peer = pair[3-i]
  local actions, distinct, failed = 0, {}, 0
  for page, entry in ipairs(current.pages) do
    local annotations = entry[1].Annots
    if annotations then
      for k = 1, #annotations do
        local ann = annotations[k]
        if ann.Subtype == "Link" and ann.A then
          local external, f, name = external_target(ann.A)
          if external then
            actions = actions + 1
            local target_page = type(name) == "string" and peer.dest[name] or nil
            local status = "ok"
            if type(f) ~= "string" or normalize(current.dir .. f) ~= peer.path then
              status = "wrong peer file"
            elseif not target_page then
              status = "absent named destination"
            end
            if status == "ok" then
              distinct[name] = true
            else
              failed = failed + 1
              io.stderr:write(string.format("%s p%d -> %s#%s (%s)\n",
                  current.path,page,tostring(f),tostring(name),status))
            end
            if out then
              out:write(table.concat({current.path,page,ann.A.S,tostring(f),tostring(name),
                  target_page or "",status},"\t"),"\n")
            end
          end
        end
      end
    end
  end
  if actions == 0 then
    failed = failed + 1
    io.stderr:write("No external PDF link annotations in ",current.path,"\n")
  end
  local n = 0
  for _ in pairs(distinct) do n = n+1 end
  print(string.format("%s (%d pages): %d external link annotations, %d distinct valid destinations, %d failures",
        current.path,#current.pages,actions,n,failed))
  failures = failures + failed
end
if out then out:close() end
os.exit(failures == 0 and 0 or 1)

/**
 * Developer feasibility probe: [Lezer's Python grammar] reads text only.
 * A returned source span is never treated as a type proof or user-facing hint.
 */
import {parser} from "@lezer/python";

function kids(node) {
  const result = [];
  for (let x = node?.firstChild; x; x = x.nextSibling) if (x.name !== "Comment") result.push(x);
  return result;
}

export function terminalBackward(source) {
  if (typeof source !== "string" || source.length > 16000) return null;
  const tree = parser.parse(source);
  let error = false;
  tree.iterate({enter(node) { if (node.type.isError) error = true; }});
  if (error) return null;
  const statements = kids(tree.topNode);
  if (statements.length === 0 || statements.slice(0, -1).some(n => !["AssignStatement", "ImportStatement"].includes(n.name))) return null;
  const statement = statements.at(-1), prior = statements.at(-2);
  if (statement.name !== "ExpressionStatement" || (prior && !/[\r\n]/.test(source.slice(prior.to, statement.from)))) return null;
  const [call, extra] = kids(statement);
  if (call?.name !== "CallExpression" || extra) return null;
  const [member, args, trailing] = kids(call);
  if (member?.name !== "MemberExpression" || args?.name !== "ArgList" || trailing) return null;
  const [receiver, dot, method, more] = kids(member);
  if (receiver?.name !== "VariableName" || dot?.name !== "." || method?.name !== "PropertyName" || more) return null;
  const name = source.slice(receiver.from,receiver.to);
  if (!/^[A-Za-z_][A-Za-z_0-9]*$/.test(name) || source.slice(method.from, method.to) !== "backward") return null;
  const tokens=kids(args).map(n=>n.name);
  if (tokens.length!==2 || tokens[0]!=="(" || tokens[1]!==")") return null;
  const line=idx=>source.slice(0,idx).split(/\r\n|[\r\n]/).length;
  // Offsets are UTF-16 browser offsets. Only line fields are compared to CPython.
  return {receiver:name,line:line(statement.from),endLine:line(statement.to),from:statement.from,to:statement.to};
}

globalThis.NNlabSyntaxProbe = Object.freeze({terminalBackward});
